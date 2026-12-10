"""End-to-End AutoTFT Milestone M5 Dual-Loop Autonomous Flywheel Orchestrator
(`PLAN_v3.0.md` §7, §8, §9, §11 M5).

Orchestrates the complete 8-stage M5 lifecycle across all 6 AutoTFT Research Agents:
  1. Initial `EnvironmentAgent` datapack check & `OpponentAgent` calibration (from
     pre-calibrated reality/MetaTFT opponent pool when provided, or trajectories)
  2. `TrainingAgent` BC cold-start (`TFT-A0-BC`) -> AlphaStar League PPO iteration 1 -> `TFT-A1`
  3. `AuditAgent` FULL non-quick G1–G5 gating & `DeploymentAgent` Dual-Brain GUI ranked
     rollout (`TFT-A1`, truth-labeled `local_simulated_50_npc`) -> `Auto-Scout` & `High-Regret`
  4. `ResearchLeadAgent` bottleneck diagnosis -> `OpponentAgent` recalibration + `TrainingAgent`
     counterfactual League PPO iteration 2 -> `TFT-A2`
  5. `AuditAgent` full G1–G5 release verification (`G3 >= 2,000` paired games, `G4 TFTBench
     exact 1,000 cases >= 90% & < 30ms`, `G5` full `>= 944` combat corpus) -> promotion of `TFT-A2`
  6. `DeploymentAgent` autonomous Dual-Brain ranked ladder climb (`local_simulated_50_npc`
     50-NPC ladder, 0 crashes, 0 desyncs, §8.1 prep budget compliance)
  7. `EnvironmentAgent` 14-day patch (`19.1b -> 19.2a`) `cdragon-sync` differential hot-migration
  8. Emits `m5_flywheel_report.json` + `m5_flywheel_report.md`, verifies `data/s19_19.1b`
     SHA-256 immutability, enforces anti-demo real-train eligibility (`validate_real_train_budget`
     & `validate_real_train_report`), and seals the `TypedResearchMemory` ledger.

REAL-SCALE ANTI-DEMO CONTRACT:
  - Default (non-`--fast`) `FlywheelConfig` enforces genuine real-scale full-game budgets:
    `bc_games >= 100` (4 styles), `bc_samples >= 20,000`, `bc_epochs >= 20`,
    `ppo_rollout_steps >= 256`, `ppo_iters >= 20/gen` (`>= 40` total), FULL non-quick
    G1–G5 on EVERY generation (`G1 >= 100k`, `G3 >= 2,000`, `G4 = 1,000`, `G5 >= 944` × `1,000`).
  - `--fast` mode is strictly stamped `is_demo_or_fast=True`, `real_train_eligible=False`,
    `real_train_passed=False`, `real_train_verdict="NOT_REAL_TRAIN (DEMO/SMOKE)"` and
    CANNOT emit a real-training PASS verdict.

Runnable as:
    python -m autotft_flywheel.flywheel_orchestrator --real-train --validate-budget-only
    python -m autotft_flywheel.flywheel_orchestrator --config E:\\TFT\\data\\m5_artifacts\\real_train\\real_train_config.json
    python -m autotft_flywheel.flywheel_orchestrator --fast --out-dir E:\\TFT\\data\\m5_fast_test
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Optional, Sequence

from .g5_calibrator import import_tft_py
from .opponent_calibration import RealityCalibratedOpponentPool
from .patch_migration import DEFAULT_NEW_PATCH
from .research_memory import TypedResearchMemory, utc_now_iso
from .six_agents import (
    AgentReport,
    AuditAgent,
    DeploymentAgent,
    EnvironmentAgent,
    OpponentAgent,
    ResearchLeadAgent,
    TrainingAgent,
    WorkOrder,
    load_high_regret_jsonl,
)
from .tftbench_eval import DEFAULT_G4_LATENCY_BUDGET_MS


# ---------------------------------------------------------------------------
# Authoritative M5 Real-Scale Training Floors (100% aligned with Verifier Rubric v1.0)
# ---------------------------------------------------------------------------

REAL_TRAIN_BUDGET_FLOORS: dict[str, Any] = {
    "require_fast_mode_false": True,
    "require_demo_mode_false": True,
    "require_quick_audit_false": True,
    "require_allow_demo_pass_false": True,
    "require_leaderboard_is_local_sim_true": True,
    "expected_ladder_type": "local_simulated_50_npc",
    "require_cargo_test_true": True,
    # BC floors
    "min_bc_games": 100,
    "min_bc_styles": 4,
    "min_bc_samples": 20_000,
    "min_bc_epochs": 20,
    "max_bc_gui_ratio": 0.15,
    "max_intra_board_shuffle_fraction": 0.05,
    "require_bc_keep_best_val": True,
    "min_bc_val_ratio": 0.10,
    "min_bc_val_top1_acc": 0.55,
    "min_bc_val_type_acc": 0.78,
    "max_bc_val_illegal_count": 0,
    "min_bc_dagger_rounds": 2,
    "min_bc_dagger_episodes": 16,
    # PPO floors
    "min_ppo_num_envs": 16,
    "min_ppo_rollout_steps": 256,
    "min_ppo_generations": 2,
    "min_ppo_iters_per_gen": 20,
    "min_ppo_total_iters": 40,
    "min_ppo_epochs": 3,
    "min_ppo_episodes_per_iter": 8,
    "min_ppo_episodes_per_gen": 200,
    "min_ppo_total_episodes": 400,
    "min_ppo_env_steps_per_gen": 60_000,
    "min_ppo_total_env_steps": 120_000,
    "require_nonzero_weight_updates": True,
    "min_ppo_exploiter_rollout_steps": 128,
    "min_ppo_eval_games": 32,
    # G1-G5 floors (enforced on BOTH iter1 and release audits)
    "min_g1_stress_combats": 100_000,
    "min_g2_fuzz_steps": 120,
    "max_g2_illegal_actions": 0,
    "min_g3_games": 2_000,
    "min_g3_gen_vs_prev_games": 500,
    "min_g3_release_gen_vs_prev_games": 2_000,
    "max_g3_alpha": 0.05,
    "g3_weak_policy_warning_avg_placement_gt": 4.5,
    "min_g4_cases": 1_000,
    "min_g4_accuracy": 0.90,
    "max_g4_latency_budget_ms": 30.0,
    "min_g5_runs": 1_000,
    "min_g5_corpus": 944,
    "min_g5_winner_ci_consistency": 0.95,
    "max_g5_clean_ood_tickets": 0,
    "min_g5_ood_probe_tickets": 1,
    # Local GUI evaluation floor
    "min_gui_eval_games": 20,
}

DEFAULT_REAL_TRAIN_STYLES: tuple[str, ...] = (
    "exploiter_rush",
    "challenger_hybrid",
    "tempo_aggressive",
    "standard_econ",
)


class RealTrainBudgetError(ValueError):
    """Raised when a configuration or run violates M5 real-scale training floors."""

    def __init__(self, violations: Sequence[str], message: Optional[str] = None) -> None:
        self.violations = [str(v) for v in violations]
        header = message or "Configuration violates M5 real-scale training budget floors"
        detail = "\n  - ".join(self.violations)
        super().__init__(f"{header} ({len(self.violations)} violation(s)):\n  - {detail}")


# ---------------------------------------------------------------------------
# Provenance & Integrity Helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _snapshot_datapack_hashes(data_dir: Path) -> dict[str, str]:
    """Snapshots SHA-256 digests of all canonical JSON files in `data/s19_19.1b`."""
    hashes: dict[str, str] = {}
    if not data_dir.is_dir():
        return hashes
    for fp in sorted(data_dir.rglob("*.json")):
        if fp.is_file():
            rel = str(fp.relative_to(data_dir)).replace("\\", "/")
            hashes[rel] = _sha256_file(fp)
    return hashes


def _compute_checkpoint_weight_l2_delta(
    ckpt_a: Optional[str | Path],
    ckpt_b: Optional[str | Path],
) -> Optional[float]:
    """Computes L2 norm delta across numeric parameter tensors of two checkpoints."""
    if not ckpt_a or not ckpt_b:
        return None
    pa, pb = Path(ckpt_a), Path(ckpt_b)
    if not pa.is_file() or not pb.is_file():
        return None
    try:
        da = json.loads(pa.read_text(encoding="utf-8"))
        db = json.loads(pb.read_text(encoding="utf-8"))
        wa = da.get("weights", da.get("state_dict", da))
        wb = db.get("weights", db.get("state_dict", db))
        sq = 0.0
        n = 0

        def _walk(xa: Any, xb: Any) -> None:
            nonlocal sq, n
            if isinstance(xa, dict) and isinstance(xb, dict):
                for k in xa:
                    if k in xb and k not in ("metadata", "extra_metadata", "config", "step_count"):
                        _walk(xa[k], xb[k])
            elif isinstance(xa, list) and isinstance(xb, list) and len(xa) == len(xb):
                for ia, ib in zip(xa, xb):
                    _walk(ia, ib)
            elif (
                isinstance(xa, (int, float))
                and isinstance(xb, (int, float))
                and not isinstance(xa, bool)
                and not isinstance(xb, bool)
            ):
                diff = float(xa) - float(xb)
                sq += diff * diff
                n += 1

        _walk(wa, wb)
        return round(sq**0.5, 6) if n > 0 else None
    except Exception:
        return None


def _resolve_pool_json_path(pool_dir_or_file: Optional[Path]) -> Optional[Path]:
    if pool_dir_or_file is None:
        return None
    p = Path(pool_dir_or_file)
    if p.is_file():
        return p
    if p.is_dir():
        for name in ("reality_calibrated_pool.json", "real_train_pool_v1.json"):
            cand = p / name
            if cand.is_file():
                return cand
        jsons = sorted(
            fp for fp in p.glob("*.json")
            if not fp.name.endswith("_rust_mix.json") and "diagnostics" not in fp.name
        )
        if jsons:
            return jsons[0]
    return None


def _load_precalibrated_pool_if_present(
    pool_dir_or_file: Optional[Path],
    *,
    memory: Optional[TypedResearchMemory] = None,
    iteration: int = 0,
) -> Optional[tuple[RealityCalibratedOpponentPool, AgentReport, dict[str, Any]]]:
    """Loads pre-calibrated `reality_calibrated_pool.json` (with MetaTFT provenance) if present."""
    pool_file = _resolve_pool_json_path(pool_dir_or_file)
    if pool_file is None:
        return None
    try:
        raw = json.loads(pool_file.read_text(encoding="utf-8"))
        pool = RealityCalibratedOpponentPool.load(pool_file)
    except Exception:
        return None

    prov = (
        dict(raw.get("provenance") or raw.get("calibration_provenance") or {})
        if isinstance(raw, dict)
        else {}
    )
    ext_meta = dict(prov.get("external_metatft", {})) if isinstance(prov.get("external_metatft"), dict) else {}
    pos_meta = dict(prov.get("position_priors", {})) if isinstance(prov.get("position_priors"), dict) else {}
    metatft_records = int(
        prov.get("metatft_positions_count")
        or pos_meta.get("metatft_records_reported")
        or ext_meta.get("boards_ingested")
        or ext_meta.get("records_ingested")
        or 0
    )
    metatft_matches = int(
        ext_meta.get("unique_matches")
        or ext_meta.get("matches_ingested")
        or (prov.get("metatft_positions_details", {}) or {}).get("unique_matches", 0)
        or 0
    )
    has_metatft = (
        bool(prov.get("metatft_positions_used", False))
        or str(prov.get("metatft_positions_status", "")).lower() == "ingested"
        or metatft_records > 0
        or metatft_matches > 0
        or str(ext_meta.get("status", "")).lower() == "ingested"
        or "metatft" in str(prov.get("pool_source", "")).lower()
    )
    source_tag = (
        f"precalibrated_metatft_reality_pool:{pool_file}"
        if has_metatft
        else f"precalibrated_reality_pool:{pool_file}"
    )

    mem_ids: list[str] = []
    if memory is not None:
        entry = memory.record_opponent_pool(pool, patch=pool.patch)
        mem_ids.append(entry.entry_id)

    top_cluster = pool.meta_clusters[0].label if pool.meta_clusters else "default"
    rep = AgentReport(
        agent_name="OpponentAgent",
        timestamp=utc_now_iso(),
        iteration=iteration,
        status="OK",
        summary=(
            f"Loaded pre-calibrated opponent pool `{pool.pool_version}` from `{pool_file.name}` "
            f"(obs={pool.opponent_observations_analyzed}, metatft_records={metatft_records}, "
            f"top=`{top_cluster}`)."
        ),
        metrics={
            "pool_version": pool.pool_version,
            "pool_sha256": pool.pool_sha256,
            "games_analyzed": pool.games_analyzed,
            "scout_snapshots_analyzed": pool.scout_snapshots_analyzed,
            "opponent_observations_analyzed": pool.opponent_observations_analyzed,
            "metatft_records_reported": metatft_records,
            "metatft_matches_reported": metatft_matches,
            "opponent_pool_source": source_tag,
            "cluster_count": len(pool.meta_clusters),
        },
        artifacts={
            "pool_json_path": str(pool_file),
            "rust_mix_json_path": str(pool_file.with_name("reality_calibrated_rust_mix.json")),
        },
        memory_entry_ids=mem_ids,
    )
    meta = {
        "opponent_pool_source": source_tag,
        "pool_json_path": str(pool_file),
        "pool_sha256": pool.pool_sha256,
        "has_metatft": has_metatft,
        "metatft_records_reported": metatft_records,
        "metatft_matches_reported": metatft_matches,
        "position_priors_used": bool(pos_meta.get("used", False)),
    }
    return pool, rep, meta


# ---------------------------------------------------------------------------
# Flywheel Configuration Dataclass (Real-Scale Default)
# ---------------------------------------------------------------------------


@dataclass
class FlywheelConfig:
    repo_root: Path
    data_dir: Path
    m3_artifacts_dir: Path
    bench_path: Path
    out_dir: Path
    seed: int = 2026
    # Anti-demo profile & truth-labeling flags (default: strict real-scale)
    budget_profile: str = "real_scale"
    fast_mode: bool = False
    demo_mode: bool = False
    quick_audit: bool = False
    allow_demo_pass: bool = False
    strict_real_train: bool = False
    leaderboard_is_local_sim: bool = True
    ladder_type: str = "local_simulated_50_npc"
    # Optional real-scale external calibration inputs
    opponent_pool_dir: Optional[Path] = None
    position_priors_path: Optional[Path] = None
    g5_bridge_dir: Optional[Path] = None
    # EntityTransformer architecture config (forwarded cleanly to BC & PPO)
    model_d_model: int = 64
    model_n_heads: int = 4
    model_n_layers: int = 2
    model_ffn_dim: int = 128
    model_weight_decay: float = 1e-4
    # Real-Scale BC budgets (128 clean Rust games across 4 styles + 4-round DAgger)
    bc_rust_styles: tuple[str, ...] = DEFAULT_REAL_TRAIN_STYLES
    bc_rust_episodes_per_style: int = 32
    bc_max_rust_samples_per_style: int = 7000
    bc_max_gui_files: int = 25
    bc_max_gui_samples: int = 1200
    bc_max_gui_ratio: float = 0.04
    bc_strip_gui_board_to_board_swaps: bool = True
    bc_strip_gui_blank_modals: bool = True
    bc_epochs: int = 30
    bc_batch_size: int = 128
    bc_lr: float = 2.5e-3
    bc_lr_end: float = 2e-4
    bc_grad_clip: float = 1.0
    bc_val_ratio: float = 0.15
    bc_keep_best_val: bool = True
    bc_early_stopping_patience: int = 6
    bc_min_epochs_before_early_stop: int = 20
    bc_dagger_rounds: int = 4
    bc_dagger_episodes: int = 32
    bc_dagger_epochs: int = 8
    bc_dagger_max_samples_per_round: int = 3500
    bc_dagger_min_bc_epochs: int = 12
    bc_dagger_teacher_style: str = "exploiter_rush"
    # Real-Scale AlphaStar League PPO budgets (full-game 320-step horizon, 32 envs, >= 20 iters/gen)
    ppo_iter1_steps: int = 20
    ppo_iter2_steps: int = 24
    ppo_num_envs: int = 32
    ppo_rollout_steps: int = 320
    ppo_epochs: int = 4
    ppo_minibatch_size: int = 128
    ppo_gamma: float = 0.99
    ppo_gae_lambda: float = 0.95
    ppo_clip_eps: float = 0.15
    ppo_vf_coef: float = 0.5
    ppo_ent_coef: float = 0.004
    ppo_kl_coef_iter1: float = 0.08
    ppo_kl_coef_iter2: float = 0.05
    ppo_lr: float = 4e-5
    ppo_lr_end: float = 1e-5
    ppo_grad_clip: float = 0.5
    ppo_max_prep_actions_per_round: int = 24
    ppo_exploiter_train_interval: int = 4
    ppo_exploiter_rollout_steps: int = 256
    ppo_snapshot_interval: int = 4
    ppo_high_regret_batch_size: int = 128
    ppo_high_regret_lr_scale: float = 0.15
    ppo_keep_best_eval: bool = True
    ppo_save_best_eval_checkpoint: bool = True
    ppo_allow_iter0_rollback: bool = False
    ppo_eval_interval: int = 4
    ppo_eval_games: int = 64
    ppo_cvar_weight_iter1: float = 0.30
    ppo_cvar_weight_iter2: float = 0.40
    ppo_anneal_steps: int = 150_000
    ppo_anneal_schedule: str = "cosine"
    ppo_min_dense_scale: float = 0.15
    ppo_honor_config_over_work_order: bool = True
    # G1-G5 Release Audit budgets (Stage 5) — FULL non-quick
    run_cargo_test: bool = True
    stress_combats: int = 100_000
    g2_fuzz_steps: int = 200
    g3_num_games: int = 2000
    g3_batch_size: int = 128
    g3_alpha: float = 0.05
    g3_gen_vs_prev_games: int = 2000
    g4_min_accuracy: float = 0.90
    g4_latency_budget_ms: float = DEFAULT_G4_LATENCY_BUDGET_MS
    g4_max_cases_per_category: Optional[int] = None
    g4_require_exact_1000: bool = True
    g5_num_runs: int = 1000
    g5_max_corpus: int = 0  # 0 == FULL corpus (>= 944 combats)
    # Iteration 1 Audit budgets (Stage 3) — FULL non-quick (NO quick_audit shortcut!)
    iter1_stress_combats: int = 100_000
    iter1_g2_fuzz_steps: int = 120
    iter1_g3_games: int = 2000
    iter1_g3_gen_vs_prev_games: int = 512
    iter1_g4_min_accuracy: float = 0.90
    iter1_g4_cases_per_cat: Optional[int] = None
    iter1_g4_require_exact_1000: bool = True
    iter1_g5_runs: int = 1000
    iter1_g5_max_corpus: int = 0  # 0 == FULL corpus (>= 944 combats)
    # Autonomous GUI Ranked Sessions (Stages 3 & 6 — local_simulated_50_npc)
    initial_lp: float = 1350.0
    target_top10_lp: float = 1500.0
    iter1_gui_games: int = 20
    iter2_gui_games: int = 30
    max_climb_games: int = 50
    # 14-Day Patch Hot-Migration (Stage 7)
    migration_new_patch: str = DEFAULT_NEW_PATCH
    migration_finetune_envs: int = 16
    migration_finetune_rollout_steps: int = 128
    migration_finetune_train_steps: int = 8
    migration_verify_steps: int = 128
    migration_g2_fuzz_steps: int = 120
    # Opponent calibration caps (0 == uncapped)
    opponent_max_games: int = 0
    # Strict M5 acceptance enforcement
    require_top10_challenger: bool = True

    @classmethod
    def full_default(
        cls,
        *,
        repo_root: Optional[str | Path] = None,
        out_dir: Optional[str | Path] = None,
        data_dir: Optional[str | Path] = None,
        m3_artifacts_dir: Optional[str | Path] = None,
        bench_path: Optional[str | Path] = None,
        opponent_pool_dir: Optional[str | Path] = None,
        position_priors_path: Optional[str | Path] = None,
        seed: int = 2026,
    ) -> "FlywheelConfig":
        """Returns the default REAL-SCALE M5 Flywheel configuration (non-smoke, non-quick)."""
        root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
        return cls(
            repo_root=root,
            data_dir=Path(data_dir) if data_dir is not None else (root / "data" / "s19_19.1b"),
            m3_artifacts_dir=(
                Path(m3_artifacts_dir)
                if m3_artifacts_dir is not None
                else (root / "data" / "m3_artifacts")
            ),
            bench_path=(
                Path(bench_path)
                if bench_path is not None
                else (root / "data" / "tftbench" / "tftbench_s19_v1.json")
            ),
            out_dir=Path(out_dir) if out_dir is not None else (root / "data" / "m5_artifacts"),
            opponent_pool_dir=Path(opponent_pool_dir) if opponent_pool_dir is not None else None,
            position_priors_path=(
                Path(position_priors_path) if position_priors_path is not None else None
            ),
            seed=seed,
            budget_profile="real_scale",
            fast_mode=False,
            demo_mode=False,
            quick_audit=False,
            allow_demo_pass=False,
            strict_real_train=False,
        )

    @classmethod
    def real_scale_default(
        cls,
        *,
        repo_root: Optional[str | Path] = None,
        out_dir: Optional[str | Path] = None,
        data_dir: Optional[str | Path] = None,
        m3_artifacts_dir: Optional[str | Path] = None,
        bench_path: Optional[str | Path] = None,
        opponent_pool_dir: Optional[str | Path] = None,
        position_priors_path: Optional[str | Path] = None,
        g5_bridge_dir: Optional[str | Path] = None,
        seed: int = 2026,
    ) -> "FlywheelConfig":
        """Returns strict real-scale configuration with `strict_real_train=True` and auto-wired
        `real_train/opponent_pools` + `real_train/positions/position_priors_by_stage.json` +
        current-engine G5 corpus when present."""
        root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
        rt_dir = root / "data" / "m5_artifacts" / "real_train"
        default_opp = rt_dir / "opponent_pools"
        default_priors = rt_dir / "positions" / "position_priors_by_stage.json"
        default_g5_ce = rt_dir / "budget" / "g5_current_engine_corpus"
        cfg = cls.full_default(
            repo_root=root,
            out_dir=out_dir if out_dir is not None else (rt_dir / "runs" / "flywheel_real_scale"),
            data_dir=data_dir,
            m3_artifacts_dir=m3_artifacts_dir,
            bench_path=bench_path,
            opponent_pool_dir=(
                opponent_pool_dir
                if opponent_pool_dir is not None
                else (default_opp if default_opp.exists() else None)
            ),
            position_priors_path=(
                position_priors_path
                if position_priors_path is not None
                else (default_priors if default_priors.is_file() else None)
            ),
            seed=seed,
        )
        if g5_bridge_dir is not None:
            cfg.g5_bridge_dir = Path(g5_bridge_dir)
        elif (default_g5_ce / "combat_truth_corpus.json").is_file():
            cfg.g5_bridge_dir = default_g5_ce
        cfg.strict_real_train = True
        return cfg

    @classmethod
    def from_real_train_json(
        cls,
        config_path: str | Path,
        *,
        out_dir: Optional[str | Path] = None,
    ) -> "FlywheelConfig":
        """Loads an authoritative `real_train_config.json` directly into a strict `FlywheelConfig`."""
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        paths = raw.get("paths", {})
        model = raw.get("model", {})
        bc = raw.get("bc", {})
        ppo = raw.get("ppo", {})
        rc = ppo.get("reward_config", {}) or {}
        aud = raw.get("audit_g1_g5", {})
        gui = raw.get("gui_eval", {})
        mig = raw.get("patch_migration", {})
        truth = raw.get("truth_labels", {})

        root = Path(paths.get("repo_root", Path(__file__).resolve().parents[2]))
        gens = list(ppo.get("generations", []))
        gen1_iters = int(
            ppo.get(
                "flywheel_iter1_steps",
                gens[0].get("ppo_iterations", 20) if len(gens) >= 1 else 20,
            )
        )
        gen2_iters = int(
            ppo.get(
                "flywheel_iter2_steps",
                gens[1].get("ppo_iterations", 24) if len(gens) >= 2 else 24,
            )
        )
        opp_dir = paths.get("opponent_pools_dir")
        priors_p = paths.get("position_priors_path")
        g5_ce_dir = paths.get("g5_current_engine_corpus_dir")
        default_out = (
            Path(out_dir)
            if out_dir is not None
            else (Path(paths.get("runs_dir", root / "data" / "m5_artifacts" / "real_train" / "runs")) / "flywheel_real_scale")
        )
        return cls(
            repo_root=root,
            data_dir=Path(paths.get("data_dir", root / "data" / "s19_19.1b")),
            m3_artifacts_dir=Path(paths.get("m3_artifacts_dir", root / "data" / "m3_artifacts")),
            bench_path=Path(paths.get("bench_path", root / "data" / "tftbench" / "tftbench_s19_v1.json")),
            out_dir=default_out,
            seed=int(raw.get("seed", 2026)),
            budget_profile=str(raw.get("budget_profile", "real_scale")),
            fast_mode=bool(raw.get("fast_mode", False)),
            demo_mode=bool(raw.get("demo_mode", False)),
            quick_audit=bool(raw.get("quick_audit", aud.get("quick_audit", False))),
            allow_demo_pass=bool(raw.get("allow_demo_pass", False)),
            strict_real_train=True,
            leaderboard_is_local_sim=bool(
                truth.get("leaderboard_is_local_sim", gui.get("leaderboard_is_local_sim", True))
            ),
            ladder_type=str(
                truth.get("ladder_type", gui.get("ladder_type", "local_simulated_50_npc"))
            ),
            opponent_pool_dir=Path(opp_dir) if opp_dir else None,
            position_priors_path=Path(priors_p) if priors_p else None,
            g5_bridge_dir=Path(g5_ce_dir) if g5_ce_dir else None,
            model_d_model=int(model.get("d_model", 64)),
            model_n_heads=int(model.get("n_heads", 4)),
            model_n_layers=int(model.get("n_layers", 2)),
            model_ffn_dim=int(model.get("ffn_dim", 128)),
            model_weight_decay=float(model.get("weight_decay", 1e-4)),
            bc_rust_styles=tuple(bc.get("rust_styles", DEFAULT_REAL_TRAIN_STYLES)),
            bc_rust_episodes_per_style=int(bc.get("rust_episodes_per_style", 32)),
            bc_max_rust_samples_per_style=int(bc.get("max_rust_samples_per_style", 7000)),
            bc_max_gui_files=int(bc.get("max_gui_files", 25)),
            bc_max_gui_samples=int(bc.get("max_gui_samples", 1200)),
            bc_max_gui_ratio=float(bc.get("max_gui_ratio", 0.04)),
            bc_strip_gui_board_to_board_swaps=bool(bc.get("strip_gui_board_to_board_swaps", True)),
            bc_strip_gui_blank_modals=bool(bc.get("strip_gui_blank_modals", True)),
            bc_epochs=int(bc.get("epochs", 30)),
            bc_batch_size=int(bc.get("batch_size", 128)),
            bc_lr=float(bc.get("lr", 2.5e-3)),
            bc_lr_end=float(bc.get("lr_end", 2e-4)),
            bc_grad_clip=float(bc.get("grad_clip", 1.0)),
            bc_val_ratio=float(bc.get("val_ratio", 0.15)),
            bc_keep_best_val=bool(bc.get("keep_best_val", True)),
            bc_early_stopping_patience=int(bc.get("early_stopping_patience", 6)),
            bc_min_epochs_before_early_stop=int(bc.get("min_epochs_before_early_stop", 20)),
            bc_dagger_rounds=int(bc.get("dagger_rounds", 4)),
            bc_dagger_episodes=int(bc.get("dagger_episodes", 32)),
            bc_dagger_epochs=int(bc.get("dagger_epochs", 8)),
            bc_dagger_max_samples_per_round=int(bc.get("dagger_max_samples_per_round", 3500)),
            bc_dagger_min_bc_epochs=int(bc.get("dagger_min_bc_epochs", 12)),
            bc_dagger_teacher_style=str(bc.get("dagger_teacher_style", "exploiter_rush")),
            ppo_iter1_steps=gen1_iters,
            ppo_iter2_steps=gen2_iters,
            ppo_num_envs=int(ppo.get("num_envs", 32)),
            ppo_rollout_steps=int(ppo.get("rollout_steps", 320)),
            ppo_epochs=int(ppo.get("ppo_epochs", 4)),
            ppo_minibatch_size=int(ppo.get("minibatch_size", 128)),
            ppo_gamma=float(ppo.get("gamma", 0.99)),
            ppo_gae_lambda=float(ppo.get("gae_lambda", 0.95)),
            ppo_clip_eps=float(ppo.get("clip_eps", 0.15)),
            ppo_vf_coef=float(ppo.get("vf_coef", 0.5)),
            ppo_ent_coef=float(ppo.get("ent_coef", 0.004)),
            ppo_kl_coef_iter1=float(ppo.get("kl_coef_iter1", 0.08)),
            ppo_kl_coef_iter2=float(ppo.get("kl_coef_iter2", 0.05)),
            ppo_lr=float(ppo.get("lr", 4e-5)),
            ppo_lr_end=float(ppo.get("lr_end", 1e-5)),
            ppo_grad_clip=float(ppo.get("grad_clip", 0.5)),
            ppo_max_prep_actions_per_round=int(ppo.get("max_prep_actions_per_round", 24)),
            ppo_exploiter_train_interval=int(ppo.get("exploiter_train_interval", 4)),
            ppo_exploiter_rollout_steps=int(ppo.get("exploiter_rollout_steps", 256)),
            ppo_snapshot_interval=int(ppo.get("snapshot_interval", 4)),
            ppo_high_regret_batch_size=int(ppo.get("high_regret_batch_size", 128)),
            ppo_high_regret_lr_scale=float(ppo.get("high_regret_lr_scale", 0.15)),
            ppo_keep_best_eval=bool(ppo.get("keep_best_eval", True)),
            ppo_save_best_eval_checkpoint=bool(ppo.get("save_best_eval_checkpoint", True)),
            ppo_allow_iter0_rollback=bool(ppo.get("allow_iter0_rollback", False)),
            ppo_eval_interval=int(ppo.get("eval_interval", 4)),
            ppo_eval_games=int(ppo.get("eval_games", 64)),
            ppo_cvar_weight_iter1=float(gens[0].get("cvar_weight", 0.30) if len(gens) >= 1 else 0.30),
            ppo_cvar_weight_iter2=float(gens[1].get("cvar_weight", 0.40) if len(gens) >= 2 else 0.40),
            ppo_anneal_steps=int(rc.get("anneal_steps", 150_000)),
            ppo_anneal_schedule=str(rc.get("anneal_schedule", "cosine")),
            ppo_min_dense_scale=float(rc.get("min_dense_scale", 0.15)),
            ppo_honor_config_over_work_order=bool(ppo.get("honor_config_over_work_order", True)),
            run_cargo_test=bool(aud.get("run_cargo_test", True)),
            stress_combats=int(aud.get("stress_combats", 100_000)),
            g2_fuzz_steps=int(aud.get("g2_fuzz_steps", 200)),
            g3_num_games=int(aud.get("g3_num_games", 2000)),
            g3_batch_size=int(aud.get("g3_batch_size", 128)),
            g3_alpha=float(aud.get("g3_alpha", 0.05)),
            g3_gen_vs_prev_games=int(aud.get("g3_release_gen_vs_prev_games", 2000)),
            g4_min_accuracy=float(aud.get("g4_min_accuracy", 0.90)),
            g4_latency_budget_ms=float(aud.get("g4_latency_budget_ms", DEFAULT_G4_LATENCY_BUDGET_MS)),
            g4_max_cases_per_category=aud.get("g4_max_cases_per_category", None),
            g4_require_exact_1000=bool(aud.get("g4_require_exact_1000", True)),
            g5_num_runs=int(aud.get("g5_num_runs", 1000)),
            g5_max_corpus=int(aud.get("g5_max_corpus", 0)),
            iter1_stress_combats=int(aud.get("iter1_stress_combats", 100_000)),
            iter1_g2_fuzz_steps=int(aud.get("iter1_g2_fuzz_steps", 120)),
            iter1_g3_games=int(aud.get("iter1_g3_games", 2000)),
            iter1_g3_gen_vs_prev_games=int(aud.get("g3_gen_vs_prev_games", 512)),
            iter1_g4_min_accuracy=float(aud.get("iter1_g4_min_accuracy", 0.90)),
            iter1_g4_cases_per_cat=aud.get("iter1_g4_cases_per_cat", None),
            iter1_g4_require_exact_1000=bool(aud.get("iter1_g4_require_exact_1000", True)),
            iter1_g5_runs=int(aud.get("iter1_g5_runs", 1000)),
            iter1_g5_max_corpus=int(aud.get("iter1_g5_max_corpus", 0)),
            initial_lp=float(gui.get("initial_lp", 1350.0)),
            target_top10_lp=float(gui.get("target_top10_lp", 1500.0)),
            iter1_gui_games=int(gui.get("iter1_gui_games", 20)),
            iter2_gui_games=int(gui.get("iter2_gui_games", 30)),
            max_climb_games=int(gui.get("max_climb_games", 50)),
            require_top10_challenger=bool(gui.get("require_top10_challenger", True)),
            migration_new_patch=str(mig.get("new_patch", DEFAULT_NEW_PATCH)),
            migration_finetune_envs=int(mig.get("finetune_envs", 16)),
            migration_finetune_rollout_steps=int(mig.get("finetune_rollout_steps", 128)),
            migration_finetune_train_steps=int(mig.get("finetune_train_steps", 8)),
            migration_verify_steps=int(mig.get("verify_steps", 128)),
            migration_g2_fuzz_steps=int(mig.get("g2_fuzz_steps", 120)),
        )

    @classmethod
    def fast_default(
        cls,
        *,
        repo_root: Optional[str | Path] = None,
        out_dir: Optional[str | Path] = None,
        data_dir: Optional[str | Path] = None,
        m3_artifacts_dir: Optional[str | Path] = None,
        bench_path: Optional[str | Path] = None,
        seed: int = 2026,
    ) -> "FlywheelConfig":
        """Rapid smoke/integration test configuration. Strictly stamped `fast_demo` and
        DISQUALIFIED from emitting a real-scale training PASS verdict."""
        root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
        return cls(
            repo_root=root,
            data_dir=Path(data_dir) if data_dir is not None else (root / "data" / "s19_19.1b"),
            m3_artifacts_dir=(
                Path(m3_artifacts_dir)
                if m3_artifacts_dir is not None
                else (root / "data" / "m3_artifacts")
            ),
            bench_path=(
                Path(bench_path)
                if bench_path is not None
                else (root / "data" / "tftbench" / "tftbench_s19_v1.json")
            ),
            out_dir=Path(out_dir) if out_dir is not None else (root / "data" / "m5_fast_artifacts"),
            seed=seed,
            budget_profile="fast_demo",
            fast_mode=True,
            demo_mode=True,
            quick_audit=True,
            allow_demo_pass=False,
            strict_real_train=False,
            leaderboard_is_local_sim=True,
            ladder_type="local_simulated_50_npc",
            bc_rust_styles=("exploiter_rush", "challenger_hybrid"),
            bc_rust_episodes_per_style=2,
            bc_max_rust_samples_per_style=200,
            bc_max_gui_files=3,
            bc_max_gui_samples=120,
            bc_max_gui_ratio=0.35,
            bc_epochs=4,
            bc_batch_size=32,
            bc_lr=3e-3,
            bc_lr_end=5e-4,
            bc_keep_best_val=False,
            bc_early_stopping_patience=0,
            bc_min_epochs_before_early_stop=4,
            bc_dagger_rounds=0,
            bc_dagger_episodes=0,
            bc_dagger_epochs=0,
            bc_dagger_max_samples_per_round=0,
            ppo_iter1_steps=1,
            ppo_iter2_steps=1,
            ppo_num_envs=4,
            ppo_rollout_steps=16,
            ppo_epochs=2,
            ppo_minibatch_size=32,
            ppo_exploiter_train_interval=0,
            ppo_exploiter_rollout_steps=16,
            ppo_snapshot_interval=1,
            ppo_high_regret_batch_size=16,
            ppo_keep_best_eval=False,
            ppo_save_best_eval_checkpoint=False,
            ppo_allow_iter0_rollback=False,
            ppo_eval_interval=1,
            ppo_eval_games=4,
            run_cargo_test=False,
            stress_combats=2_000,
            g2_fuzz_steps=20,
            g3_num_games=16,
            g3_batch_size=8,
            g3_alpha=0.25,
            g3_gen_vs_prev_games=8,
            g4_min_accuracy=0.75,
            g4_max_cases_per_category=4,
            g4_require_exact_1000=False,
            g5_num_runs=64,
            g5_max_corpus=4,
            iter1_stress_combats=1_000,
            iter1_g2_fuzz_steps=20,
            iter1_g3_games=8,
            iter1_g3_gen_vs_prev_games=8,
            iter1_g4_min_accuracy=0.75,
            iter1_g4_cases_per_cat=2,
            iter1_g4_require_exact_1000=False,
            iter1_g5_runs=32,
            iter1_g5_max_corpus=2,
            iter1_gui_games=2,
            iter2_gui_games=3,
            max_climb_games=3,
            migration_finetune_envs=4,
            migration_finetune_rollout_steps=8,
            migration_finetune_train_steps=2,
            migration_verify_steps=16,
            migration_g2_fuzz_steps=20,
            opponent_max_games=5,
            require_top10_challenger=False,
        )


# ---------------------------------------------------------------------------
# Pre-Run & Post-Run Real-Scale Budget Validators
# ---------------------------------------------------------------------------


def validate_real_train_budget(
    config: FlywheelConfig,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Validates `FlywheelConfig` against `REAL_TRAIN_BUDGET_FLOORS`.

    Refuses smoke/demo/quick-audit configurations from claiming real-scale training eligibility.
    """
    floors = REAL_TRAIN_BUDGET_FLOORS
    violations: list[str] = []

    # 1. Anti-demo & truth-label flags
    if config.fast_mode:
        violations.append("fast_mode=True is forbidden for real-scale training")
    if config.demo_mode:
        violations.append("demo_mode=True is forbidden for real-scale training")
    if config.quick_audit:
        violations.append("quick_audit=True is forbidden for real-scale training")
    if config.allow_demo_pass:
        violations.append("allow_demo_pass=True is forbidden for real-scale training")
    if str(config.budget_profile).lower() != "real_scale":
        violations.append(
            f"budget_profile={config.budget_profile!r} must equal 'real_scale'"
        )
    if not config.leaderboard_is_local_sim:
        violations.append(
            "leaderboard_is_local_sim=False is forbidden (local 50-NPC ladder must be disclosed)"
        )
    if str(config.ladder_type) != floors["expected_ladder_type"]:
        violations.append(
            f"ladder_type={config.ladder_type!r} must equal {floors['expected_ladder_type']!r}"
        )

    # 2. BC cold-start floors
    n_styles = len(config.bc_rust_styles)
    bc_games = n_styles * int(config.bc_rust_episodes_per_style)
    bc_samples = n_styles * int(config.bc_max_rust_samples_per_style)
    if n_styles < int(floors["min_bc_styles"]):
        violations.append(f"bc_styles={n_styles} < {floors['min_bc_styles']}")
    if bc_games < int(floors["min_bc_games"]):
        violations.append(f"bc_games={bc_games} < {floors['min_bc_games']}")
    if bc_samples < int(floors["min_bc_samples"]):
        violations.append(f"bc_samples={bc_samples:,} < {floors['min_bc_samples']:,}")
    if int(config.bc_epochs) < int(floors["min_bc_epochs"]):
        violations.append(f"bc_epochs={config.bc_epochs} < {floors['min_bc_epochs']}")
    if float(config.bc_max_gui_ratio) > float(floors["max_bc_gui_ratio"]):
        violations.append(
            f"bc_max_gui_ratio={config.bc_max_gui_ratio} > {floors['max_bc_gui_ratio']}"
        )
    if not config.bc_keep_best_val:
        violations.append("bc_keep_best_val=False (validation best-checkpoint retention required)")
    if float(config.bc_val_ratio) < float(floors["min_bc_val_ratio"]):
        violations.append(
            f"bc_val_ratio={config.bc_val_ratio} < {floors['min_bc_val_ratio']}"
        )
    if int(config.bc_dagger_rounds) < int(floors["min_bc_dagger_rounds"]):
        violations.append(
            f"bc_dagger_rounds={config.bc_dagger_rounds} < {floors['min_bc_dagger_rounds']}"
        )
    if int(config.bc_dagger_episodes) < int(floors["min_bc_dagger_episodes"]):
        violations.append(
            f"bc_dagger_episodes={config.bc_dagger_episodes} < {floors['min_bc_dagger_episodes']}"
        )

    # 3. League PPO full-game floors
    if int(config.ppo_num_envs) < int(floors["min_ppo_num_envs"]):
        violations.append(
            f"ppo_num_envs={config.ppo_num_envs} < {floors['min_ppo_num_envs']}"
        )
    if int(config.ppo_rollout_steps) < int(floors["min_ppo_rollout_steps"]):
        violations.append(
            f"ppo_rollout_steps={config.ppo_rollout_steps} < {floors['min_ppo_rollout_steps']}"
        )
    if int(config.ppo_iter1_steps) < int(floors["min_ppo_iters_per_gen"]):
        violations.append(
            f"ppo_gen1_iters={config.ppo_iter1_steps} < {floors['min_ppo_iters_per_gen']}"
        )
    if int(config.ppo_iter2_steps) < int(floors["min_ppo_iters_per_gen"]):
        violations.append(
            f"ppo_gen2_iters={config.ppo_iter2_steps} < {floors['min_ppo_iters_per_gen']}"
        )
    total_ppo_iters = int(config.ppo_iter1_steps) + int(config.ppo_iter2_steps)
    if total_ppo_iters < int(floors["min_ppo_total_iters"]):
        violations.append(
            f"ppo_total_iters={total_ppo_iters} < {floors['min_ppo_total_iters']}"
        )
    if int(config.ppo_epochs) < int(floors["min_ppo_epochs"]):
        violations.append(f"ppo_epochs={config.ppo_epochs} < {floors['min_ppo_epochs']}")
    steps_per_iter = int(config.ppo_num_envs) * int(config.ppo_rollout_steps)
    gen1_env_steps = steps_per_iter * int(config.ppo_iter1_steps)
    gen2_env_steps = steps_per_iter * int(config.ppo_iter2_steps)
    total_env_steps = gen1_env_steps + gen2_env_steps
    if gen1_env_steps < int(floors["min_ppo_env_steps_per_gen"]):
        violations.append(
            f"ppo_gen1_env_steps={gen1_env_steps:,} < {floors['min_ppo_env_steps_per_gen']:,}"
        )
    if gen2_env_steps < int(floors["min_ppo_env_steps_per_gen"]):
        violations.append(
            f"ppo_gen2_env_steps={gen2_env_steps:,} < {floors['min_ppo_env_steps_per_gen']:,}"
        )
    if total_env_steps < int(floors["min_ppo_total_env_steps"]):
        violations.append(
            f"ppo_total_env_steps={total_env_steps:,} < {floors['min_ppo_total_env_steps']:,}"
        )
    if int(config.ppo_exploiter_rollout_steps) < int(floors["min_ppo_exploiter_rollout_steps"]):
        violations.append(
            f"ppo_exploiter_rollout_steps={config.ppo_exploiter_rollout_steps} < "
            f"{floors['min_ppo_exploiter_rollout_steps']}"
        )
    if int(config.ppo_eval_games) < int(floors["min_ppo_eval_games"]):
        violations.append(
            f"ppo_eval_games={config.ppo_eval_games} < {floors['min_ppo_eval_games']}"
        )
    if config.ppo_allow_iter0_rollback:
        violations.append(
            "ppo_allow_iter0_rollback=True is forbidden (prevents silent L2=0.0 rollback to BC)"
        )

    # 4. Full non-quick G1-G5 floors on BOTH Iter 1 and Release
    if not config.run_cargo_test:
        violations.append("run_cargo_test=False is forbidden for real-scale G1 verification")

    for tag, s_combats, g2_fuzz, g3_g, g3_gvp, req_gvp, g4_acc, g4_cap, g4_1000, g5_runs, g5_corp in (
        (
            "iter1",
            config.iter1_stress_combats,
            config.iter1_g2_fuzz_steps,
            config.iter1_g3_games,
            config.iter1_g3_gen_vs_prev_games,
            int(floors["min_g3_gen_vs_prev_games"]),
            config.iter1_g4_min_accuracy,
            config.iter1_g4_cases_per_cat,
            config.iter1_g4_require_exact_1000,
            config.iter1_g5_runs,
            config.iter1_g5_max_corpus,
        ),
        (
            "release",
            config.stress_combats,
            config.g2_fuzz_steps,
            config.g3_num_games,
            config.g3_gen_vs_prev_games,
            int(floors["min_g3_release_gen_vs_prev_games"]),
            config.g4_min_accuracy,
            config.g4_max_cases_per_category,
            config.g4_require_exact_1000,
            config.g5_num_runs,
            config.g5_max_corpus,
        ),
    ):
        if int(s_combats) < int(floors["min_g1_stress_combats"]):
            violations.append(
                f"audit({tag}) stress_combats={s_combats:,} < {floors['min_g1_stress_combats']:,}"
            )
        if int(g2_fuzz) < int(floors["min_g2_fuzz_steps"]):
            violations.append(
                f"audit({tag}) g2_fuzz_steps={g2_fuzz} < {floors['min_g2_fuzz_steps']}"
            )
        if int(g3_g) < int(floors["min_g3_games"]):
            violations.append(
                f"audit({tag}) g3_games={g3_g} < {floors['min_g3_games']}"
            )
        if int(g3_gvp) < req_gvp:
            violations.append(
                f"audit({tag}) g3_gen_vs_prev_games={g3_gvp} < {req_gvp}"
            )
        if float(g4_acc) < float(floors["min_g4_accuracy"]):
            violations.append(
                f"audit({tag}) g4_min_accuracy={g4_acc} < {floors['min_g4_accuracy']}"
            )
        if g4_cap is not None:
            violations.append(
                f"audit({tag}) g4_max_cases_per_category={g4_cap} must be None (full 1,000 cases)"
            )
        if not bool(g4_1000):
            violations.append(
                f"audit({tag}) g4_require_exact_1000=False (exact 1,000 TFTBench cases required)"
            )
        if int(g5_runs) < int(floors["min_g5_runs"]):
            violations.append(
                f"audit({tag}) g5_num_runs={g5_runs} < {floors['min_g5_runs']}"
            )
        if int(g5_corp) != 0 and int(g5_corp) < int(floors["min_g5_corpus"]):
            violations.append(
                f"audit({tag}) g5_max_corpus={g5_corp} < {floors['min_g5_corpus']} (use 0 for full corpus)"
            )

    if float(config.g3_alpha) > float(floors["max_g3_alpha"]):
        violations.append(f"g3_alpha={config.g3_alpha} > {floors['max_g3_alpha']}")
    if float(config.g4_latency_budget_ms) > float(floors["max_g4_latency_budget_ms"]):
        violations.append(
            f"g4_latency_budget_ms={config.g4_latency_budget_ms} > {floors['max_g4_latency_budget_ms']}"
        )

    # 5. GUI evaluation floors
    if int(config.iter1_gui_games) < int(floors["min_gui_eval_games"]):
        violations.append(
            f"iter1_gui_games={config.iter1_gui_games} < {floors['min_gui_eval_games']}"
        )
    if int(config.iter2_gui_games) < int(floors["min_gui_eval_games"]):
        violations.append(
            f"iter2_gui_games={config.iter2_gui_games} < {floors['min_gui_eval_games']}"
        )

    eligible = len(violations) == 0
    is_demo_or_fast = bool(
        config.fast_mode
        or config.demo_mode
        or config.quick_audit
        or str(config.budget_profile).lower() != "real_scale"
        or not eligible
    )
    verdict_label = "REAL_SCALE_CONFIG_VALID" if eligible else "NOT_REAL_TRAIN (DEMO/SMOKE)"

    result = {
        "eligible": eligible,
        "real_train_eligible": eligible,
        "is_demo_or_fast": is_demo_or_fast,
        "verdict_label": verdict_label,
        "budget_profile": config.budget_profile,
        "violations": violations,
        "floors": dict(floors),
        "derived_budget": {
            "bc_styles": n_styles,
            "bc_games": bc_games,
            "bc_max_rust_samples": bc_samples,
            "bc_epochs": int(config.bc_epochs),
            "bc_dagger_rounds": int(config.bc_dagger_rounds),
            "ppo_env_steps_per_iter": steps_per_iter,
            "ppo_gen1_env_steps": gen1_env_steps,
            "ppo_gen2_env_steps": gen2_env_steps,
            "ppo_total_iters": total_ppo_iters,
            "ppo_total_env_steps": total_env_steps,
        },
    }
    if strict and not eligible:
        raise RealTrainBudgetError(violations)
    return result


def validate_real_train_report(
    report: "M5FlywheelReport | Mapping[str, Any]",
) -> dict[str, Any]:
    """Post-run fail-closed audit of an executed `M5FlywheelReport` against `REAL_TRAIN_BUDGET_FLOORS`."""
    floors = REAL_TRAIN_BUDGET_FLOORS
    d = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    violations: list[str] = []

    if bool(d.get("fast_mode", False)) or bool(d.get("is_demo_or_fast", False)):
        violations.append("Report flagged fast_mode/is_demo_or_fast=True")
    if d.get("datapack_immutable") is not True:
        violations.append(f"datapack_immutable={d.get('datapack_immutable')} (must be True)")

    stages = dict(d.get("stages", {}))
    s2 = dict(stages.get("stage2_bc_and_league_iter1", {}))
    s3 = dict(stages.get("stage3_iter1_audit_and_rollout", {}))
    s4 = dict(stages.get("stage4_research_lead_and_iter2", {}))
    s5 = dict(stages.get("stage5_release_audit_a2", {}))

    # --- BC Cold-Start post-run validation ---
    bc_m = dict(s2.get("bc_cold_start", {}).get("metrics", {}))
    ds_size = bc_m.get("dataset_size")
    if ds_size is None or int(ds_size) < int(floors["min_bc_samples"]):
        violations.append(f"BC dataset_size={ds_size} < {floors['min_bc_samples']:,}")
    rust_exp = dict(bc_m.get("dataset_stats", {}).get("rust_expert", {}))
    rust_styles = int(bc_m.get("rust_styles_count") or len(rust_exp))
    rust_games = int(
        bc_m.get("rust_games_collected")
        or sum(int(v.get("episodes", 0)) for v in rust_exp.values() if isinstance(v, dict))
    )
    if rust_styles < int(floors["min_bc_styles"]):
        violations.append(f"BC rust_styles={rust_styles} < {floors['min_bc_styles']}")
    if rust_games < int(floors["min_bc_games"]):
        violations.append(f"BC rust_games={rust_games} < {floors['min_bc_games']}")
    val_top1 = bc_m.get("final_val_top1_acc")
    if val_top1 is None or float(val_top1) < float(floors["min_bc_val_top1_acc"]):
        violations.append(f"BC final_val_top1_acc={val_top1} < {floors['min_bc_val_top1_acc']}")
    val_type = bc_m.get("final_val_type_acc")
    if val_type is None or float(val_type) < float(floors["min_bc_val_type_acc"]):
        violations.append(f"BC final_val_type_acc={val_type} < {floors['min_bc_val_type_acc']}")
    val_ill = bc_m.get("val_illegal_count")
    if val_ill is not None and int(val_ill) > int(floors["max_bc_val_illegal_count"]):
        violations.append(f"BC val_illegal_count={val_ill} > {floors['max_bc_val_illegal_count']}")
    shuf = bc_m.get("intra_board_shuffle_fraction")
    if shuf is None:
        shuf = bc_m.get("dataset_stats", {}).get("intra_board_shuffle_fraction")
    if shuf is not None and float(shuf) > float(floors["max_intra_board_shuffle_fraction"]):
        violations.append(
            f"BC intra_board_shuffle_fraction={float(shuf):.4f} > "
            f"{floors['max_intra_board_shuffle_fraction']}"
        )

    # --- League PPO post-run validation (TFT-A1 + TFT-A2) ---
    ppo_nodes = [
        ("TFT-A1", dict(s2.get("league_ppo_a1", {}).get("metrics", {}))),
        ("TFT-A2", dict(s4.get("league_ppo_a2", {}).get("metrics", {}))),
    ]
    total_iters = 0
    total_steps = 0
    total_eps = 0
    for gid, node_m in ppo_nodes:
        pr = dict(node_m.get("ppo_report", node_m))
        iters = int(pr.get("iterations_completed", 0))
        steps = int(pr.get("total_env_steps", 0))
        eps = int(pr.get("total_episodes_completed", 0))
        total_iters += iters
        total_steps += steps
        total_eps += eps
        if iters < int(floors["min_ppo_iters_per_gen"]):
            violations.append(f"{gid} iterations_completed={iters} < {floors['min_ppo_iters_per_gen']}")
        if steps < int(floors["min_ppo_env_steps_per_gen"]):
            violations.append(
                f"{gid} total_env_steps={steps:,} < {floors['min_ppo_env_steps_per_gen']:,}"
            )
        if eps < int(floors["min_ppo_episodes_per_gen"]):
            violations.append(
                f"{gid} total_episodes_completed={eps} < {floors['min_ppo_episodes_per_gen']}"
            )
        hist = list(pr.get("iteration_history", []))
        if not hist:
            violations.append(f"{gid} missing iteration_history")
        else:
            low_iters = [
                (idx + 1, int(h.get("episodes_in_iter", 0)))
                for idx, h in enumerate(hist)
                if int(h.get("episodes_in_iter", 0)) < int(floors["min_ppo_episodes_per_iter"])
            ]
            if low_iters:
                violations.append(
                    f"{gid} had iteration(s) with < {floors['min_ppo_episodes_per_iter']} completed episodes: {low_iters}"
                )
        # Catch silent L2=0.0 rollback (e.g. keep_best_eval reverting to parent weights!)
        w_l2 = node_m.get("weight_l2_delta_from_parent")
        if w_l2 is None:
            w_l2 = pr.get("weight_l2_delta_from_start")
        if w_l2 is not None and float(w_l2) <= 0.0:
            violations.append(
                f"{gid} weight_l2_delta={w_l2} <= 0.0 (zero net PPO weight update / silent rollback!)"
            )

    if total_iters < int(floors["min_ppo_total_iters"]):
        violations.append(f"Total PPO iterations={total_iters} < {floors['min_ppo_total_iters']}")
    if total_steps < int(floors["min_ppo_total_env_steps"]):
        violations.append(
            f"Total PPO env_steps={total_steps:,} < {floors['min_ppo_total_env_steps']:,}"
        )
    if total_eps < int(floors["min_ppo_total_episodes"]):
        violations.append(f"Total PPO episodes={total_eps} < {floors['min_ppo_total_episodes']}")

    # --- Full G1-G5 audit validation on BOTH Iter 1 and Release ---
    for tag, au in (("audit_a1", dict(s3.get("audit_a1", {}))), ("audit_a2", s5)):
        gates = dict(au.get("gates", {}))
        g1_c = gates.get("G1", {}).get("metrics", {}).get("stress_combats_executed")
        if g1_c is None or int(g1_c) < int(floors["min_g1_stress_combats"]):
            violations.append(
                f"{tag} G1 stress_combats={g1_c} < {floors['min_g1_stress_combats']:,}"
            )
        g2_ill = gates.get("G2", {}).get("metrics", {}).get("policy_illegal_actions")
        if g2_ill is None or int(g2_ill) > int(floors["max_g2_illegal_actions"]):
            violations.append(f"{tag} G2 illegal_actions={g2_ill} > 0")
        g3_n = gates.get("G3", {}).get("metrics", {}).get("num_games")
        if g3_n is None or int(g3_n) < int(floors["min_g3_games"]):
            violations.append(f"{tag} G3 num_games={g3_n} < {floors['min_g3_games']}")
        g4_ev = dict(au.get("tftbench_eval") or {})
        g4_n = g4_ev.get("total_cases")
        g4_acc = g4_ev.get("overall_accuracy")
        if g4_n is None or int(g4_n) != int(floors["min_g4_cases"]):
            violations.append(f"{tag} G4 total_cases={g4_n} != {floors['min_g4_cases']}")
        if g4_acc is None or float(g4_acc) < float(floors["min_g4_accuracy"]):
            violations.append(f"{tag} G4 overall_accuracy={g4_acc} < {floors['min_g4_accuracy']}")
        g5_res = dict(au.get("g5_result") or gates.get("G5", {}).get("metrics", {}) or {})
        g5_corp = g5_res.get("corpus_size")
        g5_runs = g5_res.get("num_runs")
        if g5_corp is None or int(g5_corp) < int(floors["min_g5_corpus"]):
            violations.append(f"{tag} G5 corpus_size={g5_corp} < {floors['min_g5_corpus']}")
        if g5_runs is None or int(g5_runs) < int(floors["min_g5_runs"]):
            violations.append(f"{tag} G5 num_runs={g5_runs} < {floors['min_g5_runs']}")

    eligible = len(violations) == 0
    return {
        "real_train_eligible": eligible,
        "verdict_label": "PASS (REAL-SCALE)" if eligible else "NOT_REAL_TRAIN (DEMO/SMOKE)",
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Report Dataclass & Markdown Renderer
# ---------------------------------------------------------------------------


@dataclass
class M5FlywheelReport:
    schema_version: int
    timestamp: str
    patch: str
    fast_mode: bool
    passed: bool
    promoted_model_id: str
    promoted_checkpoint_path: str
    duration_sec: float
    acceptance_checks: dict[str, bool]
    stages: dict[str, Any]
    agent_reports: list[dict[str, Any]]
    work_orders: list[dict[str, Any]]
    memory_summary: dict[str, Any]
    report_json_path: str
    report_md_path: str
    # Real-scale anti-demo & truth-labeling fields (defaulted for backward compatibility)
    budget_profile: str = "real_scale"
    is_demo_or_fast: bool = False
    real_train_eligible: bool = False
    real_train_passed: bool = False
    real_train_verdict: str = "FAIL"
    real_train_budget_violations: list[str] = field(default_factory=list)
    leaderboard_is_local_sim: bool = True
    ladder_type: str = "local_simulated_50_npc"
    datapack_immutable: bool = True
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp": self.timestamp,
            "patch": self.patch,
            "budget_profile": self.budget_profile,
            "fast_mode": self.fast_mode,
            "is_demo_or_fast": self.is_demo_or_fast,
            "real_train_eligible": self.real_train_eligible,
            "real_train_passed": self.real_train_passed,
            "real_train_verdict": self.real_train_verdict,
            "real_train_budget_violations": list(self.real_train_budget_violations),
            "leaderboard_is_local_sim": self.leaderboard_is_local_sim,
            "ladder_type": self.ladder_type,
            "datapack_immutable": self.datapack_immutable,
            "passed": self.passed,
            "promoted_model_id": self.promoted_model_id,
            "promoted_checkpoint_path": self.promoted_checkpoint_path,
            "duration_sec": round(self.duration_sec, 4),
            "acceptance_checks": dict(self.acceptance_checks),
            "stages": dict(self.stages),
            "agent_reports": list(self.agent_reports),
            "work_orders": list(self.work_orders),
            "memory_summary": dict(self.memory_summary),
            "provenance": dict(self.provenance),
            "report_json_path": self.report_json_path,
            "report_md_path": self.report_md_path,
        }


def render_m5_flywheel_markdown(report: M5FlywheelReport) -> str:
    """Renders the complete M5 Dual-Loop Flywheel report as GitHub-flavored Markdown."""
    if report.is_demo_or_fast or not report.real_train_eligible:
        banner_verdict = "NOT_REAL_TRAIN (DEMO/SMOKE)"
    elif report.real_train_passed and report.passed:
        banner_verdict = "PASS (REAL-SCALE)"
    else:
        banner_verdict = "FAIL (REAL-SCALE)"

    s5 = report.stages.get("stage5_release_audit_a2", {})
    s6 = report.stages.get("stage6_challenger_climb_a2", {})
    s7 = report.stages.get("stage7_patch_migration", {})
    ladder = s6.get("ranked_ladder", {})
    g1_g5_verdicts = s5.get("gate_verdicts", {})
    g3_metrics = s5.get("gates", {}).get("G3", {}).get("metrics", {})
    g3_pd = g3_metrics.get("paired_delta", {})
    g3_cand = g3_metrics.get("candidate", {})
    g4_eval = s5.get("tftbench_eval", {}) or {}
    g5_metrics = s5.get("gates", {}).get("G5", {}).get("metrics", {})

    lines: list[str] = [
        f"# AutoTFT Milestone M5 Autonomous Flywheel Report (Patch `{report.patch}`) — **{banner_verdict}**",
        "",
    ]

    if report.is_demo_or_fast or not report.real_train_eligible:
        lines.extend(
            [
                "> [!CAUTION]",
                "> **NOT ELIGIBLE FOR REAL-SCALE TRAINING PASS (`NOT_REAL_TRAIN (DEMO/SMOKE)`).**",
                "> This run executed with `--fast`, demo/smoke budgets, or post-run budget violations and",
                "> MUST NOT be reported as a Milestone M5 real-scale training PASS.",
                "",
            ]
        )
        if report.real_train_budget_violations:
            lines.append("**Real-Scale Budget Violations**:")
            for v in report.real_train_budget_violations:
                lines.append(f"- `{v}`")
            lines.append("")

    lines.extend(
        [
            f"- **Timestamp (UTC)**: `{report.timestamp}`",
            f"- **Budget Profile**: `{report.budget_profile}` (`fast_mode={report.fast_mode}`, "
            f"`is_demo_or_fast={report.is_demo_or_fast}`, `real_train_eligible={report.real_train_eligible}`)",
            f"- **Real-Train Verdict**: **{report.real_train_verdict}** (`passed={report.passed}`)",
            f"- **DataPack `s19_19.1b` SHA-256 Immutable**: `{report.datapack_immutable}`",
            f"- **Leaderboard Truth Label**: `leaderboard_is_local_sim={report.leaderboard_is_local_sim}`, "
            f"`ladder_type={report.ladder_type}` (local 50-NPC simulator table, NOT a live Riot server)",
            f"- **Promoted Model**: `{report.promoted_model_id}` (`{report.promoted_checkpoint_path}`)",
            f"- **Total Duration**: `{report.duration_sec:.2f}s`",
            f"- **TypedResearchMemory**: `{report.memory_summary.get('ledger_path', 'N/A')}` "
            f"(entries=`{report.memory_summary.get('total_entries', 0)}`, "
            f"integrity_ok=`{report.memory_summary.get('integrity_ok', False)}`)",
            "",
            "## 1. M5 Acceptance Checklist",
            "",
            "| Criterion | Status |",
            "| :--- | :---: |",
        ]
    )
    for k, ok in report.acceptance_checks.items():
        lines.append(f"| `{k}` | **{'PASS' if ok else 'FAIL'}** |")

    cand_avg_place = float(g3_cand.get("avg_placement", 0.0)) if g3_cand else 0.0
    weak_flag = (
        " [WARNING: WEAK_POLICY > 4.50]"
        if cand_avg_place > float(REAL_TRAIN_BUDGET_FLOORS["g3_weak_policy_warning_avg_placement_gt"])
        else ""
    )

    lines.extend(
        [
            "",
            "## 2. Release G1–G5 Gate Summary (`TFT-A2`)",
            "",
            "| Gate | Verdict | Key Metric |",
            "| :---: | :---: | :--- |",
            f"| **G1** | **{'PASS' if g1_g5_verdicts.get('G1') else 'FAIL'}** | "
            f"stress_combats=`{s5.get('gates', {}).get('G1', {}).get('metrics', {}).get('stress_combats_executed', 0):,}`, "
            f"cps=`{s5.get('gates', {}).get('G1', {}).get('metrics', {}).get('stress_combats_per_sec', 0):,.0f}` |",
            f"| **G2** | **{'PASS' if g1_g5_verdicts.get('G2') else 'FAIL'}** | "
            f"vocab=`{s5.get('gates', {}).get('G2', {}).get('metrics', {}).get('canonical_vocab_hash', 'N/A')}`, "
            f"illegal=`{s5.get('gates', {}).get('G2', {}).get('metrics', {}).get('policy_illegal_actions', -1)}`, "
            f"p95=`{s5.get('gates', {}).get('G2', {}).get('metrics', {}).get('policy_latency_p95_ms', 0.0):.3f}ms` |",
            f"| **G3** | **{'PASS' if g1_g5_verdicts.get('G3') else 'FAIL'}** | "
            f"games=`{g3_metrics.get('num_games', 0)}`, "
            f"raw_AvgPlace=`{cand_avg_place:.3f}`{weak_flag}, "
            f"LPΔ=`{g3_pd.get('mean_lp_delta', 0.0):+.2f}`, "
            f"one_sided_p=`{g3_pd.get('one_sided_p_value', 1.0):.6f}` |",
            f"| **G4** | **{'PASS' if g1_g5_verdicts.get('G4') else 'FAIL'}** | "
            f"TFTBench=`{g4_eval.get('overall_accuracy', 0.0):.2%}` ({g4_eval.get('total_correct', 0)}/{g4_eval.get('total_cases', 0)}), "
            f"p95=`{g4_eval.get('latency_ms', {}).get('p95_ms', 0.0):.2f}ms` |",
            f"| **G5** | **{'PASS' if g1_g5_verdicts.get('G5') else 'FAIL'}** | "
            f"winner_CI=`{g5_metrics.get('winner_ci_consistency', 0.0):.4f}`, "
            f"first_cast_MAE=`{g5_metrics.get('first_cast_mae_sec', 0.0):.4f}s`, "
            f"clean_OOD=`{g5_metrics.get('clean_ood_ticket_count', -1)}` |",
            "",
            f"## 3. Autonomous Dual-Brain Ranked Climb (`DeploymentAgent` — `{report.ladder_type}`)",
            "",
            f"- **Truth Label**: `leaderboard_is_local_sim={report.leaderboard_is_local_sim}` "
            f"(`{report.ladder_type}` — local deterministic 50-NPC table, NOT a live Riot server).",
            f"- **Games Completed (`TFT-A2`)**: `{s6.get('games_completed', 0)}` "
            f"(crashes=`{s6.get('crash_count', -1)}`, deadlocks=`{s6.get('deadlock_count', -1)}`, "
            f"desyncs=`{s6.get('desync_count', -1)}`)",
            f"- **§8.1 Prep Window Budget**: `all_windows_within_budget="
            f"{s6.get('prep_budget_stats', {}).get('all_windows_within_budget', s6.get('prep_budget_stats', {}).get('within_all_budgets', False))}`",
            f"- **Local Simulated 50-NPC Ladder**: current_lp=`{ladder.get('current_lp', 0.0):.1f}`, "
            f"peak_lp=`{ladder.get('peak_lp', 0.0):.1f}`, "
            f"server_rank=`#{ladder.get('server_rank', 50)}` (best `#{ladder.get('best_rank', 50)}`), "
            f"top10=`{ladder.get('is_top10_challenger', False)}`",
            f"- **Match Performance**: Top4=`{ladder.get('top4_rate', 0.0):.2%}`, "
            f"WinRate=`{ladder.get('win_rate', 0.0):.2%}`, AvgPlacement=`{ladder.get('avg_placement', 0.0):.2f}`",
            "",
            "## 4. 14-Day Patch Hot-Migration (`EnvironmentAgent`)",
            "",
            f"- **Patch Transition**: `{s7.get('old_patch', '19.1b')}` -> `{s7.get('new_patch', '19.2a')}` "
            f"(`{s7.get('old_vocab_hash', '')}` -> `{s7.get('new_vocab_hash', '')}`)",
            f"- **Verdict**: **{'PASS' if s7.get('passed') else 'FAIL'}** | "
            f"diff_entries=`{s7.get('diff_summary', {}).get('reverify_queue_count', 0)}`, "
            f"illegal_actions=`{s7.get('live_verification', {}).get('illegal_actions', -1)}`, "
            f"latency_p95=`{s7.get('live_verification', {}).get('latency_p95_ms', 0.0):.3f}ms`",
            "",
            "## 5. Six-Agent Execution Trace",
            "",
            "| # | Agent | Iteration | Status | Summary |",
            "| :---: | :--- | :---: | :---: | :--- |",
        ]
    )
    for idx, ar in enumerate(report.agent_reports, start=1):
        lines.append(
            f"| {idx} | `{ar.get('agent_name')}` | `{ar.get('iteration')}` | "
            f"**{ar.get('status')}** | {ar.get('summary')} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers for Configuring `autotft_rl` Safely Across Versions
# ---------------------------------------------------------------------------


def _select_top4_gui_trajectories(traj_dir: Path, max_files: int) -> list[Path]:
    """Selects high-level Top-4 GUI trajectories (`placement <= 4`) for BC cold-start."""
    if not traj_dir.is_dir():
        return []
    ranked: list[tuple[int, Path]] = []
    for fp in sorted(traj_dir.glob("game_*.jsonl")):
        placement = 8
        try:
            with fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if '"game_end"' in line:
                        rec = json.loads(line)
                        if rec.get("record_type") == "game_end":
                            placement = int(rec.get("placement", 8))
        except Exception:
            continue
        if placement <= 4:
            ranked.append((placement, fp))
    ranked.sort(key=lambda pair: (pair[0], pair[1].name))
    if not ranked:
        return sorted(traj_dir.glob("game_*.jsonl"))[:max_files]
    return [fp for _, fp in ranked[:max_files]]


def _build_bc_config(cfg: FlywheelConfig, *, telemetry_log_path: Optional[Path] = None) -> Any:
    from autotft_rl import BehaviorCloningConfig  # type: ignore

    fields = getattr(BehaviorCloningConfig, "__dataclass_fields__", {})
    candidate: dict[str, Any] = {
        "epochs": int(cfg.bc_epochs),
        "batch_size": int(cfg.bc_batch_size),
        "lr": float(cfg.bc_lr),
        "lr_end": float(cfg.bc_lr_end),
        "grad_clip": float(cfg.bc_grad_clip),
        "val_ratio": float(cfg.bc_val_ratio),
        "rust_styles": tuple(cfg.bc_rust_styles),
        "rust_episodes_per_style": int(cfg.bc_rust_episodes_per_style),
        "max_rust_samples_per_style": int(cfg.bc_max_rust_samples_per_style),
        "max_gui_files": int(cfg.bc_max_gui_files),
        "max_gui_samples": int(cfg.bc_max_gui_samples),
        "max_gui_ratio": float(cfg.bc_max_gui_ratio),
        "strip_gui_board_to_board_swaps": bool(cfg.bc_strip_gui_board_to_board_swaps),
        "strip_gui_blank_modals": bool(cfg.bc_strip_gui_blank_modals),
        "keep_best_val": bool(cfg.bc_keep_best_val),
        "early_stopping_patience": 0 if cfg.fast_mode else int(cfg.bc_early_stopping_patience),
        "min_epochs_before_early_stop": int(cfg.bc_min_epochs_before_early_stop),
        "dagger_rounds": 0 if cfg.fast_mode else int(cfg.bc_dagger_rounds),
        "dagger_episodes": 0 if cfg.fast_mode else int(cfg.bc_dagger_episodes),
        "dagger_epochs": 0 if cfg.fast_mode else int(cfg.bc_dagger_epochs),
        "dagger_max_samples_per_round": (
            0 if cfg.fast_mode else int(cfg.bc_dagger_max_samples_per_round)
        ),
        "dagger_min_bc_epochs": int(cfg.bc_dagger_min_bc_epochs),
        "dagger_teacher_style": str(cfg.bc_dagger_teacher_style),
        "position_priors_path": (
            str(cfg.position_priors_path)
            if cfg.position_priors_path is not None and Path(cfg.position_priors_path).is_file()
            else None
        ),
        "telemetry_log_path": str(telemetry_log_path) if telemetry_log_path is not None else None,
        "fast_mode": bool(cfg.fast_mode),
        "seed": int(cfg.seed),
    }
    return BehaviorCloningConfig(**{k: v for k, v in candidate.items() if k in fields})


def _build_ppo_config(
    cfg: FlywheelConfig,
    ppo_iterations: int,
    seed_offset: int = 0,
    *,
    kl_coef: Optional[float] = None,
    cvar_weight: Optional[float] = None,
    enable_high_regret: bool = True,
    telemetry_log_path: Optional[Path] = None,
) -> Any:
    from autotft_rl import PpoConfig, RewardShaperConfig  # type: ignore

    fields = getattr(PpoConfig, "__dataclass_fields__", {})
    resolved_kl = float(
        kl_coef if kl_coef is not None else (cfg.ppo_kl_coef_iter1 if seed_offset < 200 else cfg.ppo_kl_coef_iter2)
    )
    resolved_cvar = float(
        cvar_weight
        if cvar_weight is not None
        else (cfg.ppo_cvar_weight_iter1 if seed_offset < 200 else cfg.ppo_cvar_weight_iter2)
    )
    candidate: dict[str, Any] = {
        "num_envs": int(cfg.ppo_num_envs),
        "rollout_steps": int(cfg.ppo_rollout_steps),
        "total_iterations": int(ppo_iterations),
        "ppo_epochs": int(cfg.ppo_epochs),
        "minibatch_size": int(cfg.ppo_minibatch_size),
        "gamma": float(cfg.ppo_gamma),
        "gae_lambda": float(cfg.ppo_gae_lambda),
        "clip_eps": float(cfg.ppo_clip_eps),
        "vf_coef": float(cfg.ppo_vf_coef),
        "ent_coef": float(cfg.ppo_ent_coef),
        "kl_coef": resolved_kl,
        "lr": float(cfg.ppo_lr),
        "lr_end": float(cfg.ppo_lr_end),
        "grad_clip": float(cfg.ppo_grad_clip),
        "max_prep_actions_per_round": int(cfg.ppo_max_prep_actions_per_round),
        "exploiter_train_interval": 0 if cfg.fast_mode else int(cfg.ppo_exploiter_train_interval),
        "exploiter_rollout_steps": int(cfg.ppo_exploiter_rollout_steps),
        "snapshot_interval": int(cfg.ppo_snapshot_interval),
        "high_regret_batch_size": int(cfg.ppo_high_regret_batch_size),
        "high_regret_lr_scale": float(cfg.ppo_high_regret_lr_scale),
        "eval_interval": max(1, min(int(cfg.ppo_eval_interval), int(ppo_iterations))),
        "eval_games": int(cfg.ppo_eval_games),
        "keep_best_eval": False if cfg.fast_mode else bool(cfg.ppo_keep_best_eval),
        "save_best_eval_checkpoint": (
            False if cfg.fast_mode else bool(cfg.ppo_save_best_eval_checkpoint)
        ),
        "allow_iter0_rollback": bool(cfg.ppo_allow_iter0_rollback),
        "enable_high_regret_updates": bool(enable_high_regret),
        "position_priors_path": (
            str(cfg.position_priors_path)
            if cfg.position_priors_path is not None and Path(cfg.position_priors_path).is_file()
            else None
        ),
        "telemetry_log_path": str(telemetry_log_path) if telemetry_log_path is not None else None,
        "fast_mode": bool(cfg.fast_mode),
        "base_seed": int(cfg.seed) + int(seed_offset),
        "reward_config": RewardShaperConfig(
            cvar_weight=resolved_cvar,
            anneal_steps=int(cfg.ppo_anneal_steps),
            anneal_schedule=str(cfg.ppo_anneal_schedule),
            min_dense_scale=float(cfg.ppo_min_dense_scale),
        ),
    }
    return PpoConfig(**{k: v for k, v in candidate.items() if k in fields})


def _sync_work_order_to_authoritative_ppo_config(
    work_order: Optional[WorkOrder],
    ppo_config: Any,
) -> Optional[dict[str, Any]]:
    """Prevents `WorkOrder` advisory defaults (e.g., `kl_coef=0.25`) from overriding
    authoritative `FlywheelConfig` PPO schedules inside `TrainingAgent`."""
    if work_order is None or not hasattr(work_order, "parameters"):
        return None
    advisory_original = dict(work_order.parameters)
    work_order.parameters["advisory_original"] = advisory_original
    if hasattr(ppo_config, "kl_coef"):
        work_order.parameters["kl_coef"] = float(getattr(ppo_config, "kl_coef"))
    rc = getattr(ppo_config, "reward_config", None)
    if rc is not None and hasattr(rc, "cvar_weight"):
        work_order.parameters["cvar_weight"] = float(getattr(rc, "cvar_weight"))
    work_order.parameters.pop("high_regret_weight", None)
    return advisory_original


# ---------------------------------------------------------------------------
# End-to-End Orchestrator
# ---------------------------------------------------------------------------


def run_m5_flywheel(
    config: FlywheelConfig,
    *,
    tft_py_mod: Optional[Any] = None,
) -> M5FlywheelReport:
    """Executes all 8 stages of the Milestone M5 Autonomous AutoTFT Flywheel."""
    # Pre-flight anti-demo budget guardrail BEFORE importing tft_py or starting training!
    budget_verdict = validate_real_train_budget(config, strict=bool(config.strict_real_train))

    t0 = time.perf_counter()
    ts = utc_now_iso()
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_log = out_dir / "flywheel_telemetry.jsonl"
    datapack_hashes_before = _snapshot_datapack_hashes(config.data_dir)

    backend = tft_py_mod if tft_py_mod is not None else import_tft_py()

    manifest = json.loads((config.data_dir / "manifest.json").read_text(encoding="utf-8"))
    patch = str(manifest.get("patch", "19.1b"))

    # Shared tamper-evident TypedResearchMemory ledger across all 6 agents
    memory = TypedResearchMemory(out_dir / "research_memory")

    # Instantiate all 6 AutoTFT Research Agents
    lead_agent = ResearchLeadAgent(memory=memory, patch=patch)
    env_agent = EnvironmentAgent(
        config.data_dir, repo_root=config.repo_root, memory=memory, tft_py_mod=backend
    )
    opp_agent = OpponentAgent(config.data_dir, memory=memory)
    train_agent = TrainingAgent(config.data_dir, memory=memory, tft_py_mod=backend)
    audit_agent = AuditAgent(
        config.repo_root, config.data_dir, config.bench_path, memory=memory, tft_py_mod=backend
    )
    deploy_agent = DeploymentAgent(config.data_dir, memory=memory)

    agent_reports: list[AgentReport] = []
    all_work_orders: list[WorkOrder] = []
    stages: dict[str, Any] = {}

    # ==================================================================
    # Stage 1: Baseline Environment Audit & Initial Opponent Calibration
    # ==================================================================
    env_init_rep = env_agent.validate_and_audit_tickets(
        iteration=0,
        regression_seeds=16 if config.fast_mode else 64,
        base_seed=config.seed,
    )
    agent_reports.append(env_init_rep)

    precal = _load_precalibrated_pool_if_present(
        config.opponent_pool_dir,
        memory=memory,
        iteration=0,
    )
    if precal is not None:
        pool_iter0, opp_rep0, opp_source_meta = precal
    else:
        pool_iter0, opp_rep0 = opp_agent.calibrate(
            config.m3_artifacts_dir,
            out_dir / "opponent_pools",
            iteration=0,
            pool_version=f"pool_{patch}_iter0",
            max_games=config.opponent_max_games,
        )
        opp_source_meta = {
            "opponent_pool_source": f"calibrated_from_m3_trajectories:{config.m3_artifacts_dir}",
            "pool_json_path": opp_rep0.artifacts.get("pool_json_path", ""),
            "pool_sha256": pool_iter0.pool_sha256,
            "has_metatft": False,
            "metatft_records_reported": 0,
            "metatft_matches_reported": 0,
            "position_priors_used": False,
        }
    agent_reports.append(opp_rep0)
    stages["stage1_initial_calibration"] = {
        "environment_audit": env_init_rep.to_dict(),
        "opponent_pool": pool_iter0.to_dict(),
        "opponent_pool_source": opp_source_meta["opponent_pool_source"],
        "opponent_pool_meta": opp_source_meta,
    }

    # ==================================================================
    # Stage 2: BC Cold-Start (TFT-A0-BC) -> AlphaStar League PPO Iter 1 (TFT-A1)
    # ==================================================================
    m3_traj_dir = config.m3_artifacts_dir / "trajectories"
    gui_traj_files = _select_top4_gui_trajectories(
        m3_traj_dir, max_files=config.bc_max_gui_files
    )
    from autotft_rl import EntityTransformerConfig  # type: ignore

    ckpt_dir = out_dir / "checkpoints"
    model_fields = getattr(EntityTransformerConfig, "__dataclass_fields__", {})
    model_kwargs = {
        "d_model": int(config.model_d_model),
        "n_heads": int(config.model_n_heads),
        "n_layers": int(config.model_n_layers),
        "ffn_dim": int(config.model_ffn_dim),
        "lr": float(config.bc_lr),
        "weight_decay": float(config.model_weight_decay),
        "seed": int(config.seed),
    }
    policy_bc, bc_report, bc_agent_rep = train_agent.run_bc_cold_start(
        ckpt_dir,
        gui_trajectory_paths=gui_traj_files,
        opponent_pool=pool_iter0,
        output_model_id="TFT-A0-BC",
        bc_config=_build_bc_config(config, telemetry_log_path=telemetry_log),
        model_config=EntityTransformerConfig(**{k: v for k, v in model_kwargs.items() if k in model_fields}),
        iteration=0,
    )
    agent_reports.append(bc_agent_rep)

    policy_a1, league, ppo_rep1, train_rep1 = train_agent.run_league_ppo_iteration(
        policy_bc,
        ckpt_dir,
        bc_ref_policy=policy_bc,
        league=None,
        opponent_pool=pool_iter0,
        output_model_id="TFT-A1",
        ppo_config=_build_ppo_config(
            config,
            config.ppo_iter1_steps,
            seed_offset=100,
            kl_coef=config.ppo_kl_coef_iter1,
            cvar_weight=config.ppo_cvar_weight_iter1,
            enable_high_regret=False,
            telemetry_log_path=telemetry_log,
        ),
        iterations=config.ppo_iter1_steps,
        iteration=1,
    )
    agent_reports.append(train_rep1)
    a1_l2_delta = _compute_checkpoint_weight_l2_delta(
        bc_agent_rep.artifacts.get("checkpoint_path"),
        train_rep1.artifacts.get("checkpoint_path"),
    )
    if a1_l2_delta is None and hasattr(ppo_rep1, "weight_l2_delta_from_start"):
        a1_l2_delta = float(getattr(ppo_rep1, "weight_l2_delta_from_start"))
    train_rep1_dict = train_rep1.to_dict()
    train_rep1_dict.setdefault("metrics", {})["weight_l2_delta_from_parent"] = a1_l2_delta

    stages["stage2_bc_and_league_iter1"] = {
        "bc_cold_start": bc_agent_rep.to_dict(),
        "league_ppo_a1": train_rep1_dict,
    }

    # ==================================================================
    # Stage 3: Iter-1 Audit (FULL in real-scale!) & Dual-Brain GUI Rollout (TFT-A1)
    # ==================================================================
    resolved_g5_bridge_dir = (
        Path(config.g5_bridge_dir)
        if config.g5_bridge_dir is not None and (Path(config.g5_bridge_dir) / "combat_truth_corpus.json").is_file()
        else config.m3_artifacts_dir
    )
    audit_a1, audit_rep1 = audit_agent.run_full_g1_to_g5_audit(
        policy_a1,
        out_dir / "audit_a1",
        baseline_policy=None,
        opponent_pool=pool_iter0,
        checkpoint_path=train_rep1.artifacts.get("checkpoint_path"),
        bridge_dir_for_g5=resolved_g5_bridge_dir,
        iteration=1,
        run_cargo_test=False,
        stress_combats=config.iter1_stress_combats,
        g2_fuzz_steps=config.iter1_g2_fuzz_steps,
        g3_num_games=config.iter1_g3_games,
        g3_batch_size=min(config.g3_batch_size, config.iter1_g3_games),
        g3_alpha=config.g3_alpha,
        g4_min_accuracy=config.iter1_g4_min_accuracy,
        g4_latency_budget_ms=config.g4_latency_budget_ms,
        g4_max_cases_per_category=config.iter1_g4_cases_per_cat,
        g4_require_exact_1000=config.iter1_g4_require_exact_1000,
        g5_num_runs=config.iter1_g5_runs,
        g5_max_corpus=config.iter1_g5_max_corpus,
    )
    agent_reports.append(audit_rep1)

    gen_progress_a1_vs_bc: dict[str, Any] = {}
    try:
        from autotft_rl import run_paired_policy_comparison  # type: ignore

        g1_games = min(int(config.iter1_g3_gen_vs_prev_games), int(config.iter1_g3_games))
        if g1_games >= 2:
            ab_a1 = run_paired_policy_comparison(
                policy_a1,
                policy_bc,
                config.data_dir,
                num_games=g1_games,
                base_seed=config.seed + 350_000,
                opponent_profiles=pool_iter0.to_rust_opponent_mix(),
                batch_size=min(config.g3_batch_size, g1_games),
                deterministic=True,
                tft_py_mod=backend,
            )
            gen_progress_a1_vs_bc = {
                "num_games": ab_a1["num_games"],
                "candidate": ab_a1["candidate"],
                "baseline_bc": ab_a1["baseline"],
                "paired_delta": ab_a1["paired_delta"],
            }
    except Exception:
        gen_progress_a1_vs_bc = {}

    from autotft_bridge.dual_brain_runner import RankedLadderTracker  # type: ignore

    shared_ladder = RankedLadderTracker(
        initial_lp=config.initial_lp,
        leaderboard_size=50,
        top10_threshold_lp=config.target_top10_lp,
        seed=config.seed,
    )
    deploy_a1_dir = out_dir / "deploy_a1"
    session_a1, deploy_rep1 = deploy_agent.deploy_and_run_ranked_session(
        policy_a1,
        deploy_a1_dir,
        num_games=config.iter1_gui_games,
        base_seed=config.seed + 1000,
        initial_lp=config.initial_lp,
        ladder_tracker=shared_ladder,
        iteration=1,
    )
    agent_reports.append(deploy_rep1)

    memory.record_flywheel_iteration(
        {
            "iteration": 1,
            "patch": patch,
            "candidate_model_id": "TFT-A1",
            "opponent_pool_version": pool_iter0.pool_version,
            "audit_passed": audit_a1.passed,
            "gate_verdicts": {k: v.passed for k, v in audit_a1.gates.items()},
            "gui_games_completed": session_a1.get("games_completed", 0),
            "gui_desyncs": session_a1.get("desync_count", 0),
            "ranked_lp_after": session_a1.get("ranked_ladder", {}).get("current_lp"),
            "leaderboard_is_local_sim": config.leaderboard_is_local_sim,
            "ladder_type": config.ladder_type,
            "promoted": bool(audit_a1.passed and not config.fast_mode),
        },
        patch=patch,
    )
    stages["stage3_iter1_audit_and_rollout"] = {
        "audit_a1": {
            **audit_a1.to_dict(),
            "generation_progress_a1_vs_bc": gen_progress_a1_vs_bc,
        },
        "deploy_a1": {
            "games_completed": session_a1.get("games_completed", 0),
            "crash_count": session_a1.get("crash_count", 0),
            "deadlock_count": session_a1.get("deadlock_count", 0),
            "desync_count": session_a1.get("desync_count", 0),
            "prep_budget_stats": session_a1.get("prep_budget_stats", {}),
            "ranked_ladder": {
                **dict(session_a1.get("ranked_ladder", {})),
                "leaderboard_is_local_sim": config.leaderboard_is_local_sim,
                "ladder_type": config.ladder_type,
            },
            "high_regret_stats": session_a1.get("high_regret_stats", {}),
            "artifacts": session_a1.get("artifacts", {}),
        },
    }

    # ==================================================================
    # Stage 4: ResearchLead Diagnosis -> Opponent Recalibration -> Counterfactual PPO Iter 2 (TFT-A2)
    # ==================================================================
    hr_path_a1 = session_a1.get("artifacts", {}).get("high_regret_turns_path")
    hr_records_a1 = load_high_regret_jsonl(hr_path_a1) if hr_path_a1 else []

    orders_iter2, lead_rep2 = lead_agent.diagnose_and_issue_orders(
        iteration=2,
        ranked_ladder=session_a1.get("ranked_ladder"),
        tftbench_report=audit_a1.tftbench_eval,
        open_ood_tickets=audit_a1.g5_result.tickets if audit_a1.g5_result else [],
        high_regret_records=hr_records_a1,
        has_new_trajectories=True,
        schedule_patch_migration=True,
        target_new_patch=config.migration_new_patch,
    )
    all_work_orders.extend(orders_iter2)
    agent_reports.append(lead_rep2)

    wo_by_agent: dict[str, WorkOrder] = {w.target_agent: w for w in orders_iter2}

    # In real-scale mode, preserve the MetaTFT-anchored reality pool if Stage 1 loaded one
    if opp_source_meta.get("has_metatft") and not config.fast_mode:
        pool_iter2 = pool_iter0
        opp_wo = wo_by_agent.get("OpponentAgent")
        if opp_wo is not None:
            opp_wo.status = "COMPLETED"
        opp_rep2 = AgentReport(
            agent_name="OpponentAgent",
            timestamp=utc_now_iso(),
            iteration=2,
            status="OK",
            summary=(
                f"Retained MetaTFT-anchored reality pool `{pool_iter2.pool_version}` "
                f"(obs={pool_iter2.opponent_observations_analyzed}, "
                f"metatft_records={opp_source_meta['metatft_records_reported']}) "
                f"to avoid regressing opponent calibration to local-only trajectories."
            ),
            work_order_id=opp_wo.order_id if opp_wo else None,
            metrics={
                "pool_version": pool_iter2.pool_version,
                "pool_sha256": pool_iter2.pool_sha256,
                "opponent_pool_source": opp_source_meta["opponent_pool_source"],
                "metatft_records_reported": opp_source_meta["metatft_records_reported"],
            },
            artifacts={"pool_json_path": opp_source_meta["pool_json_path"]},
        )
    else:
        pool_iter2, opp_rep2 = opp_agent.calibrate(
            [config.m3_artifacts_dir, deploy_a1_dir],
            out_dir / "opponent_pools",
            iteration=2,
            pool_version=f"pool_{patch}_iter2",
            max_games=config.opponent_max_games,
            work_order=wo_by_agent.get("OpponentAgent"),
        )
    agent_reports.append(opp_rep2)

    ppo_cfg_a2 = _build_ppo_config(
        config,
        config.ppo_iter2_steps,
        seed_offset=200,
        kl_coef=config.ppo_kl_coef_iter2,
        cvar_weight=config.ppo_cvar_weight_iter2,
        enable_high_regret=True,
        telemetry_log_path=telemetry_log,
    )
    train_wo_a2 = wo_by_agent.get("TrainingAgent")
    if config.ppo_honor_config_over_work_order:
        _sync_work_order_to_authoritative_ppo_config(train_wo_a2, ppo_cfg_a2)

    policy_a2, league, ppo_rep2, train_rep2 = train_agent.run_league_ppo_iteration(
        policy_a1,
        ckpt_dir,
        bc_ref_policy=policy_bc,
        league=league,
        opponent_pool=pool_iter2,
        high_regret_records=hr_records_a1,
        output_model_id="TFT-A2",
        ppo_config=ppo_cfg_a2,
        iterations=config.ppo_iter2_steps,
        iteration=2,
        work_order=train_wo_a2,
    )
    agent_reports.append(train_rep2)
    a2_l2_delta = _compute_checkpoint_weight_l2_delta(
        train_rep1.artifacts.get("checkpoint_path"),
        train_rep2.artifacts.get("checkpoint_path"),
    )
    if a2_l2_delta is None and hasattr(ppo_rep2, "weight_l2_delta_from_start"):
        a2_l2_delta = float(getattr(ppo_rep2, "weight_l2_delta_from_start"))
    train_rep2_dict = train_rep2.to_dict()
    train_rep2_dict.setdefault("metrics", {})["weight_l2_delta_from_parent"] = a2_l2_delta

    stages["stage4_research_lead_and_iter2"] = {
        "research_lead": lead_rep2.to_dict(),
        "work_orders": [w.to_dict() for w in orders_iter2],
        "opponent_pool_iter2": pool_iter2.to_dict(),
        "league_ppo_a2": train_rep2_dict,
    }

    # ==================================================================
    # Stage 5: Full G1–G5 Release Verification & Promotion of TFT-A2
    # ==================================================================
    live_corpus_a1 = session_a1.get("artifacts", {}).get("combat_truth_corpus_path")
    audit_a2, audit_rep2 = audit_agent.run_full_g1_to_g5_audit(
        policy_a2,
        out_dir / "audit_a2",
        baseline_policy=None,
        opponent_pool=pool_iter2,
        checkpoint_path=train_rep2.artifacts.get("checkpoint_path"),
        bridge_dir_for_g5=resolved_g5_bridge_dir,
        live_combat_truth_corpus=live_corpus_a1,
        iteration=2,
        run_cargo_test=config.run_cargo_test,
        stress_combats=config.stress_combats,
        g2_fuzz_steps=config.g2_fuzz_steps,
        g3_num_games=config.g3_num_games,
        g3_batch_size=config.g3_batch_size,
        g3_alpha=config.g3_alpha,
        g4_min_accuracy=config.g4_min_accuracy,
        g4_latency_budget_ms=config.g4_latency_budget_ms,
        g4_max_cases_per_category=config.g4_max_cases_per_category,
        g4_require_exact_1000=config.g4_require_exact_1000,
        g5_num_runs=config.g5_num_runs,
        g5_max_corpus=config.g5_max_corpus,
        work_order=wo_by_agent.get("AuditAgent"),
    )
    agent_reports.append(audit_rep2)

    promoted_ckpt_path = str(train_rep2.artifacts.get("checkpoint_path", ""))
    if audit_a2.passed and budget_verdict["real_train_eligible"]:
        memory.record_league_checkpoint(
            {
                "model_id": "TFT-A2",
                "parent_id": "TFT-A1",
                "role": "promoted_release",
                "patch": patch,
                "vocab_hash": str(getattr(policy_a2, "vocab_hash", "")),
                "checkpoint_path": promoted_ckpt_path,
                "promoted": True,
                "real_train_eligible": True,
                "gate_verdicts": {k: v.passed for k, v in audit_a2.gates.items()},
            },
            patch=patch,
            tags=["release-promoted"],
        )

    # Record generation-over-generation paired telemetry (TFT-A2 vs TFT-A1) at full configured budget
    gen_progress: dict[str, Any] = {}
    try:
        from autotft_rl import run_paired_policy_comparison  # type: ignore

        gen_games = min(int(config.g3_gen_vs_prev_games), int(config.g3_num_games))
        if gen_games >= 2:
            gen_ab = run_paired_policy_comparison(
                policy_a2,
                policy_a1,
                config.data_dir,
                num_games=gen_games,
                base_seed=config.seed + 450_000,
                opponent_profiles=pool_iter2.to_rust_opponent_mix(),
                batch_size=min(config.g3_batch_size, gen_games),
                deterministic=True,
                tft_py_mod=backend,
            )
            gen_progress = {
                "num_games": gen_ab["num_games"],
                "candidate": gen_ab["candidate"],
                "baseline_a1": gen_ab["baseline"],
                "paired_delta": gen_ab["paired_delta"],
            }
    except Exception:
        gen_progress = {}

    stages["stage5_release_audit_a2"] = {
        **audit_a2.to_dict(),
        "generation_progress_a2_vs_a1": gen_progress,
    }

    # ==================================================================
    # Stage 6: Autonomous Dual-Brain Ranked Climb (local_simulated_50_npc)
    # ==================================================================
    release_ladder = RankedLadderTracker(
        initial_lp=config.initial_lp,
        leaderboard_size=50,
        top10_threshold_lp=config.target_top10_lp,
        seed=config.seed + 2,
    )
    deploy_a2_dir = out_dir / "deploy_a2"
    session_a2, deploy_rep2 = deploy_agent.deploy_and_run_ranked_session(
        policy_a2,
        deploy_a2_dir,
        num_games=config.iter2_gui_games,
        base_seed=config.seed + 5000,
        initial_lp=config.initial_lp,
        ladder_tracker=release_ladder,
        iteration=2,
        work_order=wo_by_agent.get("DeploymentAgent"),
    )
    agent_reports.append(deploy_rep2)

    total_a2_games = int(session_a2.get("games_completed", 0))
    total_a2_crashes = int(session_a2.get("crash_count", 0))
    total_a2_deadlocks = int(session_a2.get("deadlock_count", 0))
    total_a2_desyncs = int(session_a2.get("desync_count", 0))
    pb_a2 = dict(session_a2.get("prep_budget_stats", {}))
    budget_ok_a2 = bool(
        pb_a2.get("all_windows_within_budget", pb_a2.get("within_all_budgets", False))
    )
    extra_round = 0
    while (
        config.require_top10_challenger
        and not bool(session_a2.get("ranked_ladder", {}).get("is_top10_challenger", False))
        and total_a2_games < config.max_climb_games
    ):
        extra_round += 1
        step_games = min(5, config.max_climb_games - total_a2_games)
        extra_session, extra_rep = deploy_agent.deploy_and_run_ranked_session(
            policy_a2,
            out_dir / f"deploy_a2_climb_{extra_round}",
            num_games=step_games,
            base_seed=config.seed + 5000 + total_a2_games * 17,
            initial_lp=config.initial_lp,
            ladder_tracker=release_ladder,
            iteration=2,
        )
        agent_reports.append(extra_rep)
        total_a2_games += int(extra_session.get("games_completed", 0))
        total_a2_crashes += int(extra_session.get("crash_count", 0))
        total_a2_deadlocks += int(extra_session.get("deadlock_count", 0))
        total_a2_desyncs += int(extra_session.get("desync_count", 0))
        epb = dict(extra_session.get("prep_budget_stats", {}))
        budget_ok_a2 = budget_ok_a2 and bool(
            epb.get("all_windows_within_budget", epb.get("within_all_budgets", False))
        )
        session_a2 = extra_session

    final_ladder = {
        **dict(session_a2.get("ranked_ladder", {})),
        "leaderboard_is_local_sim": config.leaderboard_is_local_sim,
        "ladder_type": config.ladder_type,
    }
    memory.record_flywheel_iteration(
        {
            "iteration": 2,
            "patch": patch,
            "candidate_model_id": "TFT-A2",
            "opponent_pool_version": pool_iter2.pool_version,
            "audit_passed": audit_a2.passed,
            "gate_verdicts": {k: v.passed for k, v in audit_a2.gates.items()},
            "gui_games_completed": total_a2_games,
            "gui_desyncs": total_a2_desyncs,
            "ranked_lp_after": final_ladder.get("current_lp"),
            "server_rank_after": final_ladder.get("server_rank"),
            "top10_achieved": bool(final_ladder.get("is_top10_challenger", False)),
            "leaderboard_is_local_sim": config.leaderboard_is_local_sim,
            "ladder_type": config.ladder_type,
            "promoted": bool(audit_a2.passed and budget_verdict["real_train_eligible"]),
        },
        patch=patch,
    )
    stages["stage6_challenger_climb_a2"] = {
        "games_completed": total_a2_games,
        "crash_count": total_a2_crashes,
        "deadlock_count": total_a2_deadlocks,
        "desync_count": total_a2_desyncs,
        "prep_budget_stats": {
            **dict(session_a2.get("prep_budget_stats", {})),
            "all_windows_within_budget": budget_ok_a2,
            "within_all_budgets": budget_ok_a2,
        },
        "inference_latency": session_a2.get("inference_latency", {}),
        "ranked_ladder": final_ladder,
        "leaderboard_is_local_sim": config.leaderboard_is_local_sim,
        "ladder_type": config.ladder_type,
        "artifacts": session_a2.get("artifacts", {}),
    }

    # ==================================================================
    # Stage 7: 14-Day Patch (19.1b -> 19.2a) Differential Hot-Migration
    # ==================================================================
    patch_mig_dir = out_dir / f"patch_migration_{config.migration_new_patch}"
    mig_report, _, mig_agent_rep = env_agent.execute_patch_migration(
        policy_a2,
        patch_mig_dir,
        iteration=2,
        new_patch=config.migration_new_patch,
        finetune_envs=config.migration_finetune_envs,
        finetune_rollout_steps=config.migration_finetune_rollout_steps,
        finetune_train_steps=config.migration_finetune_train_steps,
        verify_steps=config.migration_verify_steps,
        g2_fuzz_steps=config.migration_g2_fuzz_steps,
        work_order=wo_by_agent.get("EnvironmentAgent"),
    )
    agent_reports.append(mig_agent_rep)
    stages["stage7_patch_migration"] = mig_report.to_dict()

    # ==================================================================
    # Stage 8: Immutability, Anti-Demo Post-Validation & Final Reports
    # ==================================================================
    datapack_hashes_after = _snapshot_datapack_hashes(config.data_dir)
    datapack_immutable = datapack_hashes_before == datapack_hashes_after

    mem_summary = memory.export_summary_dict()
    top10_ok = bool(final_ladder.get("is_top10_challenger", False)) or (
        float(final_ladder.get("peak_lp", 0.0)) >= config.target_top10_lp
        and int(final_ladder.get("best_rank", 99)) <= 10
    )
    gui_health_ok = (
        int(session_a1.get("crash_count", 0)) == 0
        and int(session_a1.get("deadlock_count", 0)) == 0
        and int(session_a1.get("desync_count", 0)) == 0
        and total_a2_crashes == 0
        and total_a2_deadlocks == 0
        and total_a2_desyncs == 0
        and budget_ok_a2
    )

    prelim_report_dict = {
        "fast_mode": config.fast_mode,
        "is_demo_or_fast": budget_verdict["is_demo_or_fast"],
        "datapack_immutable": datapack_immutable,
        "stages": stages,
    }
    post_verdict = validate_real_train_report(prelim_report_dict)
    combined_violations = list(
        dict.fromkeys(
            list(budget_verdict["violations"]) + list(post_verdict["violations"])
        )
    )
    real_train_eligible = bool(
        budget_verdict["real_train_eligible"] and post_verdict["real_train_eligible"]
    )
    is_demo_or_fast = bool(budget_verdict["is_demo_or_fast"] or not real_train_eligible)

    acceptance_checks: dict[str, bool] = {
        "g1_build_determinism_100k_stress": bool(audit_a2.gates["G1"].passed),
        "g2_contract_mask_zero_illegal": bool(audit_a2.gates["G2"].passed),
        "g3_fair_paired_ab_significance": bool(audit_a2.gates["G3"].passed),
        "g4_tftbench_accuracy_and_under_30ms": bool(audit_a2.gates["G4"].passed),
        "g5_reality_alignment": bool(audit_a2.gates["G5"].passed),
        "autonomous_gui_zero_desync_and_budget": gui_health_ok,
        "patch_14day_hot_migration": bool(mig_report.passed),
        "typed_research_memory_hash_integrity": bool(mem_summary.get("integrity_ok", False)),
        "datapack_sha256_immutable": datapack_immutable,
        "real_scale_budget_eligible": real_train_eligible,
    }
    if config.require_top10_challenger:
        acceptance_checks["challenger_top10_leaderboard"] = top10_ok
    else:
        acceptance_checks["challenger_ladder_recorded"] = total_a2_games > 0

    if is_demo_or_fast or not real_train_eligible:
        real_train_passed = False
        overall_passed = False
        real_train_verdict = "NOT_REAL_TRAIN (DEMO/SMOKE)"
    else:
        real_train_passed = all(acceptance_checks.values())
        overall_passed = real_train_passed
        real_train_verdict = "PASS (REAL-SCALE)" if real_train_passed else "FAIL (REAL-SCALE)"

    g5_cal_path = config.data_dir / "g5_calibrated_config.json"
    provenance = {
        "budget_profile": config.budget_profile,
        "budget_precheck": budget_verdict,
        "post_run_audit": post_verdict,
        "opponent_pool_source": opp_source_meta["opponent_pool_source"],
        "opponent_pool_meta": opp_source_meta,
        "position_priors_path": (
            str(config.position_priors_path) if config.position_priors_path is not None else None
        ),
        "position_priors_sha256": (
            _sha256_file(Path(config.position_priors_path))
            if config.position_priors_path is not None and Path(config.position_priors_path).is_file()
            else None
        ),
        "g5_calibrated_config_sha256": _sha256_file(g5_cal_path) if g5_cal_path.is_file() else None,
        "g5_bridge_dir": str(resolved_g5_bridge_dir),
        "datapack_files_hashed": len(datapack_hashes_before),
        "datapack_immutable": datapack_immutable,
        "weight_l2_deltas": {
            "bc_to_a1": a1_l2_delta,
            "a1_to_a2": a2_l2_delta,
        },
        "leaderboard_is_local_sim": config.leaderboard_is_local_sim,
        "ladder_type": config.ladder_type,
    }

    json_path = out_dir / "m5_flywheel_report.json"
    md_path = out_dir / "m5_flywheel_report.md"

    report = M5FlywheelReport(
        schema_version=2,
        timestamp=ts,
        patch=patch,
        fast_mode=config.fast_mode,
        passed=overall_passed,
        promoted_model_id="TFT-A2",
        promoted_checkpoint_path=promoted_ckpt_path,
        duration_sec=time.perf_counter() - t0,
        acceptance_checks=acceptance_checks,
        stages=stages,
        agent_reports=[r.to_dict() for r in agent_reports],
        work_orders=[w.to_dict() for w in all_work_orders],
        memory_summary=mem_summary,
        report_json_path=str(json_path),
        report_md_path=str(md_path),
        budget_profile=config.budget_profile,
        is_demo_or_fast=is_demo_or_fast,
        real_train_eligible=real_train_eligible,
        real_train_passed=real_train_passed,
        real_train_verdict=real_train_verdict,
        real_train_budget_violations=combined_violations,
        leaderboard_is_local_sim=config.leaderboard_is_local_sim,
        ladder_type=config.ladder_type,
        datapack_immutable=datapack_immutable,
        provenance=provenance,
    )

    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_m5_flywheel_markdown(report), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    repo_default = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        prog="python -m autotft_flywheel.flywheel_orchestrator",
        description="Run the AutoTFT Milestone M5 6-Agent Dual-Loop Autonomous Flywheel.",
    )
    parser.add_argument("--repo-root", default=str(repo_default))
    parser.add_argument("--data-dir", default=str(repo_default / "data" / "s19_19.1b"))
    parser.add_argument("--m3-artifacts-dir", default=str(repo_default / "data" / "m3_artifacts"))
    parser.add_argument(
        "--bench-path",
        default=str(repo_default / "data" / "tftbench" / "tftbench_s19_v1.json"),
    )
    parser.add_argument("--out-dir", default=str(repo_default / "data" / "m5_artifacts"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Rapid smoke/integration mode (strictly DISQUALIFIED from real-train PASS)",
    )
    parser.add_argument(
        "--real-train",
        action="store_true",
        help="Enforce strict real-scale training floors; hard-refuse --fast/demo/below-floor flags",
    )
    parser.add_argument(
        "--budget-profile",
        choices=("real_scale", "fast_demo"),
        default=None,
        help="Budget profile: real_scale (default) or fast_demo (smoke tests only)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to authoritative real_train_config.json",
    )
    parser.add_argument(
        "--opponent-pool-dir",
        default=None,
        help="Path to pre-calibrated opponent_pools directory or reality_calibrated_pool.json",
    )
    parser.add_argument(
        "--position-priors-path",
        default=None,
        help="Path to position_priors_by_stage.json",
    )
    parser.add_argument(
        "--g5-bridge-dir",
        default=None,
        help="Optional current-engine G5 corpus directory (contains combat_truth_corpus.json + bridge_soak_report.json)",
    )
    parser.add_argument(
        "--validate-budget-only",
        action="store_true",
        help="Validate configuration against REAL_TRAIN_BUDGET_FLOORS and exit (0=valid, 2=rejected)",
    )
    parser.add_argument("--skip-cargo-test", action="store_true")
    parser.add_argument("--bc-epochs", type=int, default=None)
    parser.add_argument("--bc-episodes-per-style", type=int, default=None)
    parser.add_argument("--ppo-iter1-steps", type=int, default=None)
    parser.add_argument("--ppo-iter2-steps", type=int, default=None)
    parser.add_argument("--ppo-num-envs", type=int, default=None)
    parser.add_argument("--ppo-rollout-steps", type=int, default=None)
    parser.add_argument("--g3-games", type=int, default=None)
    parser.add_argument("--g4-min-accuracy", type=float, default=None)
    parser.add_argument("--g5-max-corpus", type=int, default=None)
    parser.add_argument("--iter1-gui-games", type=int, default=None)
    parser.add_argument("--iter2-gui-games", type=int, default=None)
    parser.add_argument("--new-patch", default=DEFAULT_NEW_PATCH)
    args = parser.parse_args(argv)

    # Hard-refuse contradictory real-train + demo flags
    if args.real_train and (args.fast or args.budget_profile == "fast_demo"):
        print(
            "[REAL-TRAIN REJECTED] Cannot combine --real-train with --fast or --budget-profile fast_demo.",
            file=sys.stderr,
        )
        return 2
    if args.config and (args.fast or args.budget_profile == "fast_demo"):
        print(
            "[REAL-TRAIN REJECTED] Cannot combine --config with --fast or --budget-profile fast_demo.",
            file=sys.stderr,
        )
        return 2

    if args.config:
        cfg = FlywheelConfig.from_real_train_json(
            args.config,
            out_dir=args.out_dir if args.out_dir != str(repo_default / "data" / "m5_artifacts") else None,
        )
    elif args.fast or args.budget_profile == "fast_demo":
        cfg = FlywheelConfig.fast_default(
            repo_root=args.repo_root,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            m3_artifacts_dir=args.m3_artifacts_dir,
            bench_path=args.bench_path,
            seed=args.seed,
        )
    elif args.real_train:
        cfg = FlywheelConfig.real_scale_default(
            repo_root=args.repo_root,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            m3_artifacts_dir=args.m3_artifacts_dir,
            bench_path=args.bench_path,
            opponent_pool_dir=args.opponent_pool_dir,
            position_priors_path=args.position_priors_path,
            seed=args.seed,
        )
    else:
        cfg = FlywheelConfig.full_default(
            repo_root=args.repo_root,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            m3_artifacts_dir=args.m3_artifacts_dir,
            bench_path=args.bench_path,
            opponent_pool_dir=args.opponent_pool_dir,
            position_priors_path=args.position_priors_path,
            seed=args.seed,
        )

    if args.opponent_pool_dir is not None:
        cfg.opponent_pool_dir = Path(args.opponent_pool_dir)
    if args.position_priors_path is not None:
        cfg.position_priors_path = Path(args.position_priors_path)
    if args.g5_bridge_dir is not None:
        cfg.g5_bridge_dir = Path(args.g5_bridge_dir)
    if args.skip_cargo_test:
        cfg.run_cargo_test = False
    if args.bc_epochs is not None:
        cfg.bc_epochs = args.bc_epochs
    if args.bc_episodes_per_style is not None:
        cfg.bc_rust_episodes_per_style = args.bc_episodes_per_style
    if args.ppo_iter1_steps is not None:
        cfg.ppo_iter1_steps = args.ppo_iter1_steps
    if args.ppo_iter2_steps is not None:
        cfg.ppo_iter2_steps = args.ppo_iter2_steps
    if args.ppo_num_envs is not None:
        cfg.ppo_num_envs = args.ppo_num_envs
    if args.ppo_rollout_steps is not None:
        cfg.ppo_rollout_steps = args.ppo_rollout_steps
    if args.g3_games is not None:
        cfg.g3_num_games = args.g3_games
    if args.g4_min_accuracy is not None:
        cfg.g4_min_accuracy = args.g4_min_accuracy
    if args.g5_max_corpus is not None:
        cfg.g5_max_corpus = args.g5_max_corpus
    if args.iter1_gui_games is not None:
        cfg.iter1_gui_games = args.iter1_gui_games
    if args.iter2_gui_games is not None:
        cfg.iter2_gui_games = args.iter2_gui_games
    cfg.migration_new_patch = str(args.new_patch)

    if args.validate_budget_only or args.real_train or args.config:
        try:
            verdict = validate_real_train_budget(cfg, strict=True)
        except RealTrainBudgetError as exc:
            print(f"[REAL-TRAIN REJECTED] {exc}", file=sys.stderr)
            return 2
        if args.validate_budget_only:
            print(json.dumps(verdict, indent=2, ensure_ascii=False))
            return 0

    report = run_m5_flywheel(cfg)
    print(
        f"[M5 AutoTFT Flywheel] Verdict: {report.real_train_verdict} "
        f"(passed={report.passed}, {report.duration_sec:.2f}s)"
    )
    for k, ok in report.acceptance_checks.items():
        print(f"  - [{'PASS' if ok else 'FAIL'}] {k}")
    print(f"  JSON: {report.report_json_path}")
    print(f"  MD:   {report.report_md_path}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
