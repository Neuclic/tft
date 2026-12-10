"""AutoTFT Six Specialized Research Agents (`PLAN_v3.0.md` §9.1, §9.2, §11 M5).

Implements the complete 6-agent autonomous research & verification architecture:

1. `ResearchLeadAgent`: Aggregates ranked Challenger LP/placement ladder, `TFTBench`
   per-category accuracy, `G5` OOD divergence tickets, and high-regret turn analytics ->
   identifies top bottleneck -> issues prioritized typed `WorkOrder`s logged to
   `TypedResearchMemory`.
2. `EnvironmentAgent`: Handles `G5` OOD tickets, datapack fidelity & deterministic
   regression checks, and 14-day patch differential hot-migration via
   `tools/cdragon-sync/diff_patch.py` & `patch_migration.py`.
3. `OpponentAgent`: Runs `opponent_calibration.py` on newest live GUI trajectories ->
   refreshes `RealityCalibratedOpponentPool` & logs versioned snapshot to
   `TypedResearchMemory`.
4. `TrainingAgent`: Consumes `ResearchLeadAgent` work orders +
   `RealityCalibratedOpponentPool` + `HighRegretRecord` batch -> runs `autotft_rl`
   BC cold-start (`TFT-A0-BC`) and AlphaStar League PPO iterations (`TFT-A1 -> TFT-An`)
   with counterfactual high-regret resampling and opponent mix updates.
5. `AuditAgent`: Runs the FULL **G1–G5** five-gate verification suite on any candidate
   `TFT-A(k)` (`G1` release build/tests + determinism + 100k stress, `G2` contract lock +
   `EntityTransformer` checkpoint & 0 illegal actions, `G3` >= 2,000 paired games on frozen
   `VecMacroEnv` with exact Student's t-test p < 0.05 & Asymmetric Challenger LP, `G4`
   `TFTBench` 1,000 cases >= 90.0% & < 30ms via `DualBrainTftBenchSolver` + unseen seeds,
   `G5` reality alignment against live GUI combat ground truth corpus).
6. `DeploymentAgent`: Deploys promoted `TFT-A(k)` into `autotft_bridge.dual_brain_runner`,
   executes autonomous GUI ranked matches (monitoring 0 crashes, 0 desyncs, §8.1 prep
   latency budget), archives trajectories/combat truth/Auto-Scout/high-regret turns, and
   updates the Challenger Top-10 Leaderboard!

Pure Python 3.11 stdlib + `tft_py` + `autotft_rl` + `autotft_bridge`.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
import time
from typing import Any, Optional, Sequence

from .g2_contract import (
    ACTION_MASK_LEN,
    NUM_TOKENS,
    OBS_CONTRACT_VERSION,
    OBS_FLAT_LEN,
    TOKEN_DIM,
    build_canonical_contract_metadata,
)
from .g5_calibrator import (
    detect_divergences,
    evaluate_matchup_g5,
    import_tft_py,
)
from .g5_gate import load_combat_truth_corpus, run_g5_gate
from .g5_models import G5DivergenceTicket, G5GateResult, GateCheckResult
from .gates_g1_g4 import (
    GateStageResult,
    run_g1_gate,
    run_g2_gate,
    run_g3_gate,
    run_g4_gate,
)
from .opponent_calibration import (
    RealityCalibratedOpponentPool,
    apply_opponent_pool_to_vec_env,
    calibrate_opponent_pool_from_trajectories,
)
from .patch_migration import (
    DEFAULT_NEW_PATCH,
    PatchMigrationReport,
    _choose_fast_legal_expert_action,
    _is_action_legal_in_mask,
    _unpack_f32_buffer,
    _unpack_u8_buffer,
    run_patch_hot_migration,
)
from .research_memory import TypedResearchMemory, utc_now_iso
from .tftbench_eval import (
    DEFAULT_G4_LATENCY_BUDGET_MS,
    TftBenchBaselineSolver,
    TftBenchEvalReport,
    TftBenchSolver,
    summarize_latencies,
)


# ---------------------------------------------------------------------------
# Shared Typed WorkOrder & AgentReport Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class WorkOrder:
    """Typed directive issued by `ResearchLeadAgent` and logged in `TypedResearchMemory`."""

    order_id: str
    created_at: str
    iteration: int
    target_agent: str
    priority: str  # "P0" | "P1" | "P2"
    bottleneck_category: str
    title: str
    rationale: str
    patch: str = "19.1b"
    issued_by: str = "ResearchLeadAgent"
    parameters: dict[str, Any] = field(default_factory=dict)
    status: str = "ISSUED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "created_at": self.created_at,
            "iteration": self.iteration,
            "issued_by": self.issued_by,
            "target_agent": self.target_agent,
            "priority": self.priority,
            "bottleneck_category": self.bottleneck_category,
            "title": self.title,
            "rationale": self.rationale,
            "patch": self.patch,
            "parameters": dict(self.parameters),
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkOrder":
        return cls(
            order_id=str(data["order_id"]),
            created_at=str(data.get("created_at", utc_now_iso())),
            iteration=int(data.get("iteration", 0)),
            target_agent=str(data["target_agent"]),
            priority=str(data.get("priority", "P1")),
            bottleneck_category=str(data.get("bottleneck_category", "general")),
            title=str(data["title"]),
            rationale=str(data.get("rationale", "")),
            patch=str(data.get("patch", "19.1b")),
            issued_by=str(data.get("issued_by", "ResearchLeadAgent")),
            parameters=dict(data.get("parameters", {})),
            status=str(data.get("status", "ISSUED")),
        )


@dataclass
class AgentReport:
    """Structured execution report returned by every AutoTFT specialized agent."""

    agent_name: str
    timestamp: str
    iteration: int
    status: str  # "OK" | "WARN" | "FAIL"
    summary: str
    work_order_id: Optional[str] = None
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    memory_entry_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "timestamp": self.timestamp,
            "iteration": self.iteration,
            "status": self.status,
            "summary": self.summary,
            "work_order_id": self.work_order_id,
            "metrics": dict(self.metrics),
            "artifacts": dict(self.artifacts),
            "memory_entry_ids": list(self.memory_entry_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentReport":
        return cls(
            agent_name=str(data["agent_name"]),
            timestamp=str(data.get("timestamp", utc_now_iso())),
            iteration=int(data.get("iteration", 0)),
            status=str(data.get("status", "OK")),
            summary=str(data.get("summary", "")),
            work_order_id=data.get("work_order_id"),
            metrics=dict(data.get("metrics", {})),
            artifacts=dict(data.get("artifacts", {})),
            memory_entry_ids=list(data.get("memory_entry_ids", [])),
        )


@dataclass
class FullFiveGateAudit:
    """Unified G1–G5 audit bundle produced by `AuditAgent` for candidate `TFT-A(k)`."""

    model_id: str
    patch: str
    timestamp: str
    passed: bool
    gates: dict[str, GateStageResult]
    tftbench_eval: Optional[TftBenchEvalReport] = None
    g5_result: Optional[G5GateResult] = None
    live_corpus_g5_summary: dict[str, Any] = field(default_factory=dict)
    duration_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "patch": self.patch,
            "timestamp": self.timestamp,
            "passed": self.passed,
            "gate_verdicts": {k: v.passed for k, v in self.gates.items()},
            "gates": {k: v.to_dict() for k, v in self.gates.items()},
            "tftbench_eval": (
                self.tftbench_eval.to_dict(include_cases=False)
                if self.tftbench_eval is not None
                else None
            ),
            "g5_result": self.g5_result.to_dict() if self.g5_result is not None else None,
            "live_corpus_g5_summary": dict(self.live_corpus_g5_summary),
            "duration_sec": round(self.duration_sec, 4),
        }


# ---------------------------------------------------------------------------
# Agent 1: ResearchLeadAgent
# ---------------------------------------------------------------------------


class ResearchLeadAgent:
    """Diagnoses bottlenecks across Ranked LP, TFTBench, G5 OOD, and High-Regret turns,
    and issues prioritized typed `WorkOrder`s for the next flywheel iteration."""

    name = "ResearchLeadAgent"

    def __init__(
        self,
        memory: Optional[TypedResearchMemory] = None,
        *,
        patch: str = "19.1b",
    ) -> None:
        self.memory = memory
        self.patch = patch

    def diagnose_and_issue_orders(
        self,
        *,
        iteration: int,
        ranked_ladder: Optional[dict[str, Any]] = None,
        tftbench_report: Optional[dict[str, Any] | TftBenchEvalReport] = None,
        open_ood_tickets: Optional[Sequence[G5DivergenceTicket | dict[str, Any]]] = None,
        high_regret_records: Optional[Sequence[dict[str, Any]]] = None,
        has_new_trajectories: bool = True,
        schedule_patch_migration: bool = False,
        target_new_patch: str = DEFAULT_NEW_PATCH,
    ) -> tuple[list[WorkOrder], AgentReport]:
        ts = utc_now_iso()
        orders: list[WorkOrder] = []
        mem_ids: list[str] = []

        # Collect open OOD tickets from caller or TypedResearchMemory
        tickets = list(open_ood_tickets or [])
        if not tickets and self.memory is not None:
            tickets = [t.to_dict() for t in self.memory.get_open_tickets(self.patch)]

        # Parse TFTBench per-category accuracy to identify weakest tactical pillar
        bench_dict = (
            tftbench_report.to_dict(include_cases=False)
            if isinstance(tftbench_report, TftBenchEvalReport)
            else (dict(tftbench_report) if isinstance(tftbench_report, dict) else {})
        )
        per_cat = bench_dict.get("per_category", {})
        weakest_cat: Optional[str] = None
        weakest_acc = 1.0
        for cat, stats in per_cat.items():
            acc = float(stats.get("accuracy", 1.0)) if isinstance(stats, dict) else 1.0
            if acc < weakest_acc:
                weakest_acc = acc
                weakest_cat = str(cat)
        overall_bench_acc = float(bench_dict.get("overall_accuracy", 0.0)) if bench_dict else None

        # Parse ranked ladder stats
        ladder = dict(ranked_ladder or {})
        current_lp = float(ladder.get("current_lp", 1350.0))
        server_rank = int(ladder.get("server_rank", 50))
        top4_rate = float(ladder.get("top4_rate", 0.50))
        avg_place = float(ladder.get("avg_placement", 4.5))
        p_dist = ladder.get("placement_distribution", {}) or {}
        total_games = max(1, sum(int(v) for v in p_dist.values())) if p_dist else 1
        bot2_rate = (int(p_dist.get("7", p_dist.get(7, 0))) + int(p_dist.get("8", p_dist.get(8, 0)))) / total_games

        hr_list = list(high_regret_records or [])
        hr_count = len(hr_list)

        # Determine primary bottleneck
        bottlenecks: list[str] = []
        if tickets:
            bottlenecks.append(f"g5_ood_tickets({len(tickets)})")
        if weakest_cat and weakest_acc < 0.90:
            bottlenecks.append(f"tftbench_{weakest_cat}({weakest_acc:.1%})")
        if bot2_rate >= 0.20:
            bottlenecks.append(f"left_tail_bot2_risk({bot2_rate:.1%})")
        if hr_count > 0:
            bottlenecks.append(f"high_regret_turns({hr_count})")
        if current_lp < 1500.0 or server_rank > 10:
            bottlenecks.append(f"challenger_lp_gap({current_lp:.0f}LP,rank={server_rank})")
        top_bottleneck = bottlenecks[0] if bottlenecks else "league_policy_refinement"

        order_seq = 0

        def _make_order(
            target_agent: str,
            priority: str,
            bottleneck_category: str,
            title: str,
            rationale: str,
            parameters: dict[str, Any],
        ) -> WorkOrder:
            nonlocal order_seq
            order_seq += 1
            wo = WorkOrder(
                order_id=f"WO-IT{iteration:02d}-{order_seq:02d}-{target_agent[:4].upper()}",
                created_at=ts,
                iteration=iteration,
                target_agent=target_agent,
                priority=priority,
                bottleneck_category=bottleneck_category,
                title=title,
                rationale=rationale,
                patch=self.patch,
                parameters=parameters,
            )
            orders.append(wo)
            if self.memory is not None:
                entry = self.memory.record_work_order(wo, patch=self.patch)
                mem_ids.append(entry.entry_id)
            return wo

        # 1. EnvironmentAgent order if OOD tickets exist or patch migration scheduled
        if tickets:
            _make_order(
                target_agent="EnvironmentAgent",
                priority="P0",
                bottleneck_category="g5_ood",
                title=f"Resolve {len(tickets)} G5 OOD divergence ticket(s)",
                rationale=(
                    "Open G5 OOD tickets must be audited against S19 datapack fidelity "
                    "and deterministic simulation invariants before policy promotion."
                ),
                parameters={"ticket_count": len(tickets), "verify_determinism": True},
            )
        if schedule_patch_migration:
            _make_order(
                target_agent="EnvironmentAgent",
                priority="P1",
                bottleneck_category="patch_hot_migration",
                title=f"Execute 14-day differential patch migration ({self.patch} -> {target_new_patch})",
                rationale=(
                    "Verify cdragon-sync patch diff, CardsFormer weight hot-migration, "
                    "fast fine-tuning burst, and new-patch G2 contract lock."
                ),
                parameters={"old_patch": self.patch, "new_patch": target_new_patch},
            )

        # 2. OpponentAgent recalibration order when fresh GUI trajectories exist
        if has_new_trajectories:
            _make_order(
                target_agent="OpponentAgent",
                priority="P1",
                bottleneck_category="opponent_meta_shift",
                title="Recalibrate RealityCalibratedOpponentPool from live Auto-Scout trajectories",
                rationale=(
                    "Cluster latest live GUI opponent meta comps, stage power curves, "
                    "roll-down timing, and item-slam rates for league training."
                ),
                parameters={"pool_version": f"pool_{self.patch}_iter{iteration}"},
            )

        # 3. TrainingAgent order with concrete adaptive hyperparameter tuning
        cvar_weight = 0.45 if bot2_rate >= 0.20 else 0.30
        kl_coef = 0.25 if iteration >= 2 else 0.30
        hr_weight = 2.0 if hr_count >= 5 else (1.5 if hr_count > 0 else 1.0)
        train_priority = "P0" if (current_lp < 1500.0 or (overall_bench_acc is not None and overall_bench_acc < 0.90)) else "P1"
        _make_order(
            target_agent="TrainingAgent",
            priority=train_priority,
            bottleneck_category=(
                "high_regret_counterfactual" if hr_count > 0 else "challenger_lp_push"
            ),
            title=f"Run AlphaStar League PPO iteration {iteration} with CVaR + High-Regret resampling",
            rationale=(
                f"Top bottleneck: {top_bottleneck}. "
                f"Ranked LP={current_lp:.0f} (rank={server_rank}, Top4={top4_rate:.1%}, AvgPlace={avg_place:.2f}), "
                f"High-Regret turns={hr_count}, weakest TFTBench={weakest_cat or 'N/A'}."
            ),
            parameters={
                "cvar_weight": cvar_weight,
                "kl_coef": kl_coef,
                "high_regret_weight": hr_weight,
                "use_high_regret_resampling": hr_count > 0,
                "focus_tftbench_category": weakest_cat,
                "target_model_id": f"TFT-A{iteration}",
            },
        )

        # 4. AuditAgent G1–G5 release verification order
        _make_order(
            target_agent="AuditAgent",
            priority="P0",
            bottleneck_category="five_gate_release_audit",
            title=f"Execute full G1–G5 five-gate audit on candidate TFT-A{iteration}",
            rationale=(
                "Enforce G1 determinism/100k stress, G2 contract & zero illegal actions, "
                "G3 >= 2,000 paired games (p < 0.05), G4 TFTBench >= 90% & < 30ms, and G5 reality alignment."
            ),
            parameters={
                "candidate_model_id": f"TFT-A{iteration}",
                "g4_min_accuracy": 0.90,
                "g4_latency_budget_ms": DEFAULT_G4_LATENCY_BUDGET_MS,
            },
        )

        # 5. DeploymentAgent autonomous ranked rollout order
        _make_order(
            target_agent="DeploymentAgent",
            priority="P1",
            bottleneck_category="live_ranked_rollout",
            title=f"Deploy promoted TFT-A{iteration} to Dual-Brain GUI ranked climb",
            rationale=(
                "Verify 0 crashes, 0 desyncs, §8.1 prep latency budget, archive fresh "
                "Auto-Scout & High-Regret feedback, and climb toward Challenger Top-10 (>= 1500 LP)."
            ),
            parameters={"candidate_model_id": f"TFT-A{iteration}", "target_lp": 1500.0},
        )

        report = AgentReport(
            agent_name=self.name,
            timestamp=ts,
            iteration=iteration,
            status="OK",
            summary=(
                f"Diagnosed primary bottleneck `{top_bottleneck}` "
                f"(LP={current_lp:.0f}, rank={server_rank}, OOD_tickets={len(tickets)}, "
                f"high_regret={hr_count}); issued {len(orders)} prioritized WorkOrders."
            ),
            metrics={
                "top_bottleneck": top_bottleneck,
                "all_bottlenecks": bottlenecks,
                "open_ood_ticket_count": len(tickets),
                "high_regret_count": hr_count,
                "ranked_current_lp": current_lp,
                "ranked_server_rank": server_rank,
                "ranked_top4_rate": round(top4_rate, 4),
                "ranked_bot2_rate": round(bot2_rate, 4),
                "tftbench_overall_accuracy": overall_bench_acc,
                "tftbench_weakest_category": weakest_cat,
                "tftbench_weakest_accuracy": round(weakest_acc, 4) if weakest_cat else None,
                "orders_issued": len(orders),
            },
            artifacts={"work_orders": [w.to_dict() for w in orders]},
            memory_entry_ids=mem_ids,
        )
        return orders, report


# ---------------------------------------------------------------------------
# Agent 2: EnvironmentAgent
# ---------------------------------------------------------------------------


class EnvironmentAgent:
    """Validates S19 datapack fidelity & deterministic regressions, audits G5 OOD tickets,
    and executes 14-day differential patch hot-migrations."""

    name = "EnvironmentAgent"

    def __init__(
        self,
        data_dir: str | Path,
        *,
        repo_root: Optional[str | Path] = None,
        memory: Optional[TypedResearchMemory] = None,
        tft_py_mod: Optional[Any] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.repo_root = (
            Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
        )
        self.memory = memory
        self._tft_py = tft_py_mod

    def _backend(self) -> Any:
        if self._tft_py is None:
            self._tft_py = import_tft_py()
        return self._tft_py

    def validate_and_audit_tickets(
        self,
        *,
        iteration: int = 0,
        open_tickets: Optional[Sequence[G5DivergenceTicket | dict[str, Any]]] = None,
        regression_seeds: int = 64,
        base_seed: int = 20260,
        work_order: Optional[WorkOrder] = None,
    ) -> AgentReport:
        """Validates datapack fidelity, audits OOD tickets, and runs deterministic regression check."""
        ts = utc_now_iso()
        backend = self._backend()
        mem_ids: list[str] = []

        val_rep = dict(backend.validate_datapack(str(self.data_dir)))
        valid = bool(val_rep.get("valid", False))
        overall_fid = val_rep.get("fidelity", {}).get("overall", {})
        exact_ratio = float(overall_fid.get("exact_ratio", 0.0))
        patch = str(val_rep.get("patch", "19.1b"))

        if self.memory is not None:
            e = self.memory.record_patch_audit(val_rep, tags=["m5", "environment-agent", "fidelity"])
            mem_ids.append(e.entry_id)

        # Deterministic regression check over canonical S19 matchups
        matchup_files = sorted((self.data_dir / "matchups").glob("*.json"))
        det_hashes: dict[str, str] = {}
        det_errors: list[str] = []
        for idx, mf in enumerate(matchup_files):
            try:
                cm = backend.compile_matchup_json(
                    str(self.data_dir), mf.read_text(encoding="utf-8")
                )
                r1 = backend.simulate_batch(cm, num_runs=regression_seeds, base_seed=base_seed + idx * 100)
                r2 = backend.simulate_batch(cm, num_runs=regression_seeds, base_seed=base_seed + idx * 100)
                if int(r1["aggregate_hash"]) != int(r2["aggregate_hash"]):
                    det_errors.append(f"Hash mismatch on {mf.name}")
                det_hashes[mf.name] = f"{int(r1['aggregate_hash']):016x}"
            except Exception as exc:
                det_errors.append(f"Failed on {mf.name}: {exc}")

        tickets_list = [
            t.to_dict() if hasattr(t, "to_dict") else dict(t) for t in (open_tickets or [])
        ]
        ticket_triage = [
            {
                "ticket_id": t.get("ticket_id", "unknown"),
                "severity": t.get("severity", "WARN"),
                "category": t.get("category", "unknown"),
                "suspected_champions": t.get("suspected_champions", []),
                "datapack_exact": exact_ratio >= 1.0,
            }
            for t in tickets_list
        ]

        ok = valid and exact_ratio >= 1.0 and len(det_errors) == 0
        if work_order is not None:
            work_order.status = "COMPLETED" if ok else "BLOCKED"

        return AgentReport(
            agent_name=self.name,
            timestamp=ts,
            iteration=iteration,
            status="OK" if ok else "FAIL",
            summary=(
                f"Validated S19 {patch} datapack (valid={valid}, exact={exact_ratio:.2%}), "
                f"deterministic regression on {len(det_hashes)} matchups (errors={len(det_errors)}), "
                f"triaged {len(ticket_triage)} OOD ticket(s)."
            ),
            work_order_id=work_order.order_id if work_order else None,
            metrics={
                "patch": patch,
                "datapack_valid": valid,
                "exact_ratio": round(exact_ratio, 6),
                "matchups_checked": len(det_hashes),
                "determinism_errors": det_errors,
                "determinism_hashes": det_hashes,
                "ood_tickets_triaged": len(ticket_triage),
            },
            artifacts={"ticket_triage": ticket_triage},
            memory_entry_ids=mem_ids,
        )

    def execute_patch_migration(
        self,
        source_policy: Any,
        out_dir: str | Path,
        *,
        iteration: int = 0,
        new_patch: str = DEFAULT_NEW_PATCH,
        balance_tweaks: Optional[dict[str, Any]] = None,
        finetune_envs: int = 8,
        finetune_rollout_steps: int = 24,
        finetune_train_steps: int = 4,
        verify_steps: int = 48,
        g2_fuzz_steps: int = 60,
        work_order: Optional[WorkOrder] = None,
    ) -> tuple[PatchMigrationReport, Any, AgentReport]:
        """Executes isolated 14-day differential patch hot-migration (`19.1b -> 19.2a`)."""
        ts = utc_now_iso()
        report, migrated_policy = run_patch_hot_migration(
            base_data_dir=self.data_dir,
            source_policy=source_policy,
            out_dir=out_dir,
            new_patch=new_patch,
            balance_tweaks=balance_tweaks,
            repo_root=self.repo_root,
            finetune_envs=finetune_envs,
            finetune_rollout_steps=finetune_rollout_steps,
            finetune_train_steps=finetune_train_steps,
            verify_steps=verify_steps,
            g2_fuzz_steps=g2_fuzz_steps,
            memory=self.memory,
            tft_py_mod=self._backend(),
        )
        if work_order is not None:
            work_order.status = "COMPLETED" if report.passed else "BLOCKED"
        mem_ids = []
        if self.memory is not None:
            latest = self.memory.get_latest_entry("patch_migration", patch=new_patch)
            if latest is not None:
                mem_ids.append(latest.entry_id)

        agent_report = AgentReport(
            agent_name=self.name,
            timestamp=ts,
            iteration=iteration,
            status="OK" if report.passed else "FAIL",
            summary=(
                f"14-day patch migration {report.old_patch}->{report.new_patch} "
                f"{'PASSED' if report.passed else 'FAILED'}: "
                f"vocab {report.old_vocab_hash}->{report.new_vocab_hash}, "
                f"diff_entries={report.diff_summary.get('reverify_queue_count', 0)}, "
                f"illegal_actions={report.live_verification.get('illegal_actions', -1)}, "
                f"p95={report.live_verification.get('latency_p95_ms', 0.0):.3f}ms."
            ),
            work_order_id=work_order.order_id if work_order else None,
            metrics=report.to_dict(),
            artifacts={
                "isolated_pack_dir": report.isolated_pack_dir,
                "diff_json_path": report.diff_json_path,
                "diff_md_path": report.diff_md_path,
                "migrated_checkpoint_path": report.migrated_checkpoint_path,
            },
            memory_entry_ids=mem_ids,
        )
        return report, migrated_policy, agent_report


# ---------------------------------------------------------------------------
# Agent 3: OpponentAgent
# ---------------------------------------------------------------------------


class OpponentAgent:
    """Calibrates `RealityCalibratedOpponentPool` from live GUI Auto-Scout trajectories
    and produces exact 7-seat Rust `VecMacroEnv.set_opponent_mix(...)` configs."""

    name = "OpponentAgent"

    def __init__(
        self,
        data_dir: str | Path,
        *,
        memory: Optional[TypedResearchMemory] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.memory = memory

    def calibrate(
        self,
        trajectory_sources: str | Path | Sequence[str | Path],
        out_dir: str | Path,
        *,
        iteration: int = 0,
        pool_version: Optional[str] = None,
        max_games: int = 0,
        num_clusters: int = 5,
        work_order: Optional[WorkOrder] = None,
    ) -> tuple[RealityCalibratedOpponentPool, AgentReport]:
        ts = utc_now_iso()
        resolved_ver = pool_version or (
            work_order.parameters.get("pool_version") if work_order else None
        ) or f"pool_iter{iteration}"

        pool = calibrate_opponent_pool_from_trajectories(
            trajectory_sources,
            data_dir=self.data_dir,
            pool_version=resolved_ver,
            max_games=max_games,
            num_clusters=num_clusters,
        )
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        pool_file = pool.save(out_path / f"{pool.pool_version}.json")
        rust_mix_file = out_path / f"{pool.pool_version}_rust_mix.json"
        rust_mix_file.write_text(
            json.dumps(pool.to_rust_opponent_mix(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        mem_ids: list[str] = []
        if self.memory is not None:
            entry = self.memory.record_opponent_pool(pool, patch=pool.patch)
            mem_ids.append(entry.entry_id)

        if work_order is not None:
            work_order.status = "COMPLETED"

        top_cluster = pool.meta_clusters[0].label if pool.meta_clusters else "default"
        report = AgentReport(
            agent_name=self.name,
            timestamp=ts,
            iteration=iteration,
            status="OK",
            summary=(
                f"Calibrated opponent pool `{pool.pool_version}` from {pool.games_analyzed} games / "
                f"{pool.scout_snapshots_analyzed} Auto-Scout snapshots -> "
                f"{len(pool.meta_clusters)} meta clusters (top: `{top_cluster}`), "
                f"7-seat Rust mix ready."
            ),
            work_order_id=work_order.order_id if work_order else None,
            metrics={
                "pool_version": pool.pool_version,
                "pool_sha256": pool.pool_sha256,
                "games_analyzed": pool.games_analyzed,
                "scout_snapshots_analyzed": pool.scout_snapshots_analyzed,
                "opponent_observations_analyzed": pool.opponent_observations_analyzed,
                "cluster_count": len(pool.meta_clusters),
                "top_meta_clusters": [
                    {"label": c.label, "play_rate": round(c.play_rate, 4), "style": c.dominant_style}
                    for c in pool.meta_clusters[:5]
                ],
                "peak_rolldown_rounds": pool.rolldown_distribution.peak_rolldown_rounds,
                "overall_item_slam_rate": round(pool.item_slam_stats.overall_slam_rate, 4),
            },
            artifacts={
                "pool_json_path": str(pool_file),
                "rust_mix_json_path": str(rust_mix_file),
            },
            memory_entry_ids=mem_ids,
        )
        return pool, report


# ---------------------------------------------------------------------------
# Agent 4: TrainingAgent
# ---------------------------------------------------------------------------


def load_high_regret_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Loads `HighRegretRecord` JSONL records exported by `autotft_bridge.dual_brain_runner`."""
    fp = Path(path)
    if not fp.is_file():
        return []
    out: list[dict[str, Any]] = []
    with fp.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except Exception:
                continue
    return out


class TrainingAgent:
    """Executes BC cold-start (`TFT-A0-BC`) and AlphaStar League PPO iterations (`TFT-A1 -> TFT-An`)
    integrating `RealityCalibratedOpponentPool`, `ResearchLeadAgent` work orders, and
    counterfactual `HighRegretRecord` resampling."""

    name = "TrainingAgent"

    def __init__(
        self,
        data_dir: str | Path,
        *,
        memory: Optional[TypedResearchMemory] = None,
        tft_py_mod: Optional[Any] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.memory = memory
        self._tft_py = tft_py_mod

    def _backend(self) -> Any:
        if self._tft_py is None:
            self._tft_py = import_tft_py()
        return self._tft_py

    def run_bc_cold_start(
        self,
        out_dir: str | Path,
        *,
        gui_trajectory_paths: Optional[Sequence[str | Path]] = None,
        opponent_pool: Optional[RealityCalibratedOpponentPool] = None,
        output_model_id: str = "TFT-A0-BC",
        bc_config: Optional[Any] = None,
        model_config: Optional[Any] = None,
        iteration: int = 0,
    ) -> tuple[Any, Any, AgentReport]:
        """Runs Behavior Cloning cold-start from GUI trajectories + Rust expert rollouts."""
        from autotft_rl import (  # type: ignore
            BehaviorCloningTrainer,
            EntityTransformerPolicy,
        )

        ts = utc_now_iso()
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        backend = self._backend()

        policy = EntityTransformerPolicy.for_datapack(
            self.data_dir,
            config=model_config,
            model_id=output_model_id,
            tft_py_mod=backend,
        )
        trainer = BehaviorCloningTrainer(
            policy,
            self.data_dir,
            config=bc_config,
            tft_py_mod=backend,
        )
        ckpt_path = out_path / f"{output_model_id}.ckpt.json"
        rep_path = out_path / f"{output_model_id}_bc_report.json"

        traj_strs = [str(p) for p in (gui_trajectory_paths or [])] or None
        opp_profiles = opponent_pool.to_rust_opponent_mix() if opponent_pool is not None else None
        train_kwargs: dict[str, Any] = {
            "gui_trajectory_paths": traj_strs,
            "output_model_id": output_model_id,
            "checkpoint_path": ckpt_path,
            "report_path": rep_path,
        }
        if opp_profiles is not None:
            train_kwargs["opponent_profiles"] = opp_profiles
        try:
            bc_report = trainer.train(**train_kwargs)
        except TypeError:
            train_kwargs.pop("opponent_profiles", None)
            bc_report = trainer.train(**train_kwargs)
        bc_dict = bc_report.to_dict() if hasattr(bc_report, "to_dict") else dict(bc_report)

        mem_ids: list[str] = []
        if self.memory is not None:
            e = self.memory.record_league_checkpoint(
                {
                    "model_id": output_model_id,
                    "role": "bc_cold_start",
                    "patch": str(getattr(policy, "patch", "19.1b")),
                    "vocab_hash": str(getattr(policy, "vocab_hash", "")),
                    "checkpoint_path": str(ckpt_path),
                    "promoted": False,
                    "metrics": bc_dict,
                },
                patch=str(getattr(policy, "patch", "19.1b")),
            )
            mem_ids.append(e.entry_id)

        agent_report = AgentReport(
            agent_name=self.name,
            timestamp=ts,
            iteration=iteration,
            status="OK",
            summary=(
                f"BC cold-start `{output_model_id}` complete: "
                f"loss={bc_dict.get('initial_train_loss', bc_dict.get('initial_loss', 0.0)):.4f}"
                f"->{bc_dict.get('final_train_loss', bc_dict.get('final_loss', 0.0)):.4f}, "
                f"val_top1={bc_dict.get('final_val_top1_acc', bc_dict.get('val_top1_acc', 0.0)):.2%}, "
                f"val_type={bc_dict.get('final_val_type_acc', 0.0):.2%}."
            ),
            metrics=bc_dict,
            artifacts={
                "checkpoint_path": str(ckpt_path),
                "bc_report_path": str(rep_path),
            },
            memory_entry_ids=mem_ids,
        )
        return policy, bc_report, agent_report

    def run_league_ppo_iteration(
        self,
        main_policy: Any,
        out_dir: str | Path,
        *,
        bc_ref_policy: Optional[Any] = None,
        league: Optional[Any] = None,
        opponent_pool: Optional[RealityCalibratedOpponentPool] = None,
        high_regret_records: Optional[Sequence[dict[str, Any]]] = None,
        high_regret_jsonl_path: Optional[str | Path] = None,
        output_model_id: str = "TFT-A1",
        ppo_config: Optional[Any] = None,
        iterations: Optional[int] = None,
        iteration: int = 1,
        work_order: Optional[WorkOrder] = None,
    ) -> tuple[Any, Any, Any, AgentReport]:
        """Runs one AlphaStar League PPO iteration with calibrated opponents & high-regret resampling.

        Returns `(trained_policy, league, ppo_report, agent_report)`.
        """
        from autotft_rl import (  # type: ignore
            LeaguePpoTrainer,
            PopulationLeague,
            PpoConfig,
        )

        ts = utc_now_iso()
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        backend = self._backend()

        # Prepare or update PopulationLeague with latest Reality-Calibrated Opponents
        calibrated_mix = opponent_pool.to_rust_opponent_mix() if opponent_pool is not None else None
        if league is None:
            league = PopulationLeague(calibrated_profiles=calibrated_mix)
        elif calibrated_mix is not None and hasattr(league, "update_calibrated_opponents"):
            league.update_calibrated_opponents(calibrated_mix)

        # Clone main policy so previous generation stays intact for fair G3 paired comparison!
        parent_id = str(getattr(main_policy, "model_id", "TFT-A0-BC"))
        if hasattr(main_policy, "clone"):
            candidate_policy = main_policy.clone(model_id=output_model_id, parent_id=parent_id)
        else:
            candidate_policy = main_policy

        # Apply ResearchLeadAgent WorkOrder tuning parameters if provided
        cfg = ppo_config if ppo_config is not None else PpoConfig()
        if work_order is not None:
            wo_params = work_order.parameters
            if "kl_coef" in wo_params and hasattr(cfg, "kl_coef"):
                cfg.kl_coef = max(float(cfg.kl_coef), float(wo_params["kl_coef"]))
            if "cvar_weight" in wo_params:
                if hasattr(cfg, "reward_config") and hasattr(cfg.reward_config, "cvar_weight"):
                    cfg.reward_config.cvar_weight = float(wo_params["cvar_weight"])
                elif hasattr(cfg, "cvar_weight"):
                    cfg.cvar_weight = float(wo_params["cvar_weight"])
            if "high_regret_weight" in wo_params and hasattr(cfg, "high_regret_lr_scale"):
                cfg.high_regret_lr_scale = min(0.30, 0.15 * float(wo_params["high_regret_weight"]))

        # Gather high-regret records from in-memory list and/or JSONL archive
        hr_records: list[dict[str, Any]] = list(high_regret_records or [])
        if high_regret_jsonl_path is not None:
            hr_records.extend(load_high_regret_jsonl(high_regret_jsonl_path))

        ckpt_path = out_path / f"{output_model_id}.ckpt.json"
        rep_path = out_path / f"{output_model_id}_ppo_report.json"

        trainer = LeaguePpoTrainer(
            self.data_dir,
            candidate_policy,
            bc_ref_policy=bc_ref_policy,
            league=league,
            config=cfg,
            tft_py_mod=backend,
        )
        ppo_report = trainer.train(
            iterations=iterations,
            output_model_id=output_model_id,
            checkpoint_path=ckpt_path,
            report_path=rep_path,
            external_high_regret=hr_records if hr_records else None,
        )
        ppo_dict = ppo_report.to_dict() if hasattr(ppo_report, "to_dict") else dict(ppo_report)

        # Register trained checkpoint into PopulationLeague history for future self-play diversity
        if hasattr(league, "register_past_checkpoint"):
            frozen_copy = (
                candidate_policy.clone(model_id=f"{output_model_id}-frozen")
                if hasattr(candidate_policy, "clone")
                else candidate_policy
            )
            league.register_past_checkpoint(
                frozen_copy,
                entry_id=f"past_{output_model_id}",
                checkpoint_path=ckpt_path,
                step=int(getattr(candidate_policy, "step_count", iteration)),
            )

        mem_ids: list[str] = []
        patch = str(getattr(candidate_policy, "patch", "19.1b"))
        if self.memory is not None:
            if hr_records:
                hr_entry = self.memory.record_high_regret_batch(
                    {
                        "iteration": iteration,
                        "target_model_id": output_model_id,
                        "record_count": len(hr_records),
                        "mean_regret_score": round(
                            sum(float(r.get("regret_score", 0.0)) for r in hr_records)
                            / max(1, len(hr_records)),
                            4,
                        ),
                        "source_path": str(high_regret_jsonl_path) if high_regret_jsonl_path else None,
                    },
                    patch=patch,
                )
                mem_ids.append(hr_entry.entry_id)

            ckpt_entry = self.memory.record_league_checkpoint(
                {
                    "model_id": output_model_id,
                    "parent_id": parent_id,
                    "role": "main_league_ppo",
                    "patch": patch,
                    "vocab_hash": str(getattr(candidate_policy, "vocab_hash", "")),
                    "checkpoint_path": str(ckpt_path),
                    "opponent_pool_version": opponent_pool.pool_version if opponent_pool else None,
                    "high_regret_ingested": len(hr_records),
                    "promoted": False,
                    "metrics": ppo_dict,
                },
                patch=patch,
            )
            mem_ids.append(ckpt_entry.entry_id)

        if work_order is not None:
            work_order.status = "COMPLETED"

        agent_report = AgentReport(
            agent_name=self.name,
            timestamp=ts,
            iteration=iteration,
            status="OK",
            summary=(
                f"League PPO `{output_model_id}` (parent=`{parent_id}`) complete: "
                f"high_regret_ingested={len(hr_records)}, "
                f"opponent_pool=`{opponent_pool.pool_version if opponent_pool else 'default'}`."
            ),
            work_order_id=work_order.order_id if work_order else None,
            metrics={
                "model_id": output_model_id,
                "parent_id": parent_id,
                "high_regret_ingested": len(hr_records),
                "ppo_report": ppo_dict,
            },
            artifacts={
                "checkpoint_path": str(ckpt_path),
                "ppo_report_path": str(rep_path),
            },
            memory_entry_ids=mem_ids,
        )
        return candidate_policy, league, ppo_report, agent_report


# ---------------------------------------------------------------------------
# Agent 5: AuditAgent (FULL G1–G5 Five-Gate Verification Suite)
# ---------------------------------------------------------------------------


def _run_policy_vs_gen0_paired_vec_macro_env(
    data_dir: Path,
    candidate_policy: Any,
    num_games: int,
    base_seed: int,
    tft_py: Any,
    *,
    opponent_pool: Optional[RealityCalibratedOpponentPool] = None,
    batch_size: int = 128,
    deterministic: bool = True,
) -> tuple[list[int], list[int], int]:
    """Runs `num_games` paired 8-player S19 games on frozen Rust `VecMacroEnv` with
    IDENTICAL matched seeds and identical calibrated 7-seat opponents, comparing
    neural `candidate_policy` against the Gen-0 Player-View legal-mask baseline."""
    cand_placements: list[int] = []
    base_placements: list[int] = []
    total_combats = 0
    chunk = max(1, min(int(batch_size), int(num_games)))

    offset = 0
    while offset < num_games:
        n = min(chunk, num_games - offset)
        seed_here = base_seed + offset

        # --- Candidate neural policy rollout ---
        try:
            env_cand = tft_py.VecMacroEnv(str(data_dir), num_envs=n, base_seed=seed_here, auto_reset=False)
        except TypeError:
            env_cand = tft_py.VecMacroEnv(str(data_dir), num_envs=n, base_seed=seed_here)
        if opponent_pool is not None:
            apply_opponent_pool_to_vec_env(env_cand, opponent_pool)

        prep_streak = [0] * n
        steps = 0
        while steps < 2500:
            dbytes = _unpack_u8_buffer(env_cand.done_view())[:n]
            if all(b != 0 for b in dbytes):
                break
            obs_mv = memoryview(env_cand.obs_view())
            mask_mv = memoryview(env_cand.mask_view())
            try:
                mbytes_c = mask_mv.tobytes()
                if hasattr(candidate_policy, "select_action_batch"):
                    res = candidate_policy.select_action_batch(
                        obs_mv, mask_mv, n, deterministic=deterministic, seed=seed_here + steps
                    )
                    raw_acts = res["actions"]
                    acts = []
                    for i in range(n):
                        if dbytes[i]:
                            acts.append((9, 0, 0))
                            continue
                        a = (int(raw_acts[i][0]), int(raw_acts[i][1]), int(raw_acts[i][2]))
                        if a[0] == 9:
                            prep_streak[i] = 0
                        else:
                            prep_streak[i] += 1
                            if prep_streak[i] >= 28 and mbytes_c[i * ACTION_MASK_LEN + 9] == 1:
                                a = (9, 0, 0)
                                prep_streak[i] = 0
                        acts.append(a)
                else:
                    obs_all = _unpack_f32_buffer(obs_mv)
                    mask_all = _unpack_u8_buffer(mask_mv)
                    acts = []
                    for i in range(n):
                        if dbytes[i]:
                            acts.append((9, 0, 0))
                        else:
                            o_i = obs_all[i * OBS_FLAT_LEN : (i + 1) * OBS_FLAT_LEN]
                            m_i = mask_all[i * ACTION_MASK_LEN : (i + 1) * ACTION_MASK_LEN]
                            out = candidate_policy.select_action(o_i, m_i, deterministic=deterministic)
                            a = tuple(out["action"])
                            if a[0] == 9:
                                prep_streak[i] = 0
                            else:
                                prep_streak[i] += 1
                                if prep_streak[i] >= 28 and m_i[9] == 1:
                                    a = (9, 0, 0)
                                    prep_streak[i] = 0
                            acts.append(a)
            finally:
                obs_mv.release()
                mask_mv.release()
            env_cand.step_batch(acts)
            steps += 1

        cand_placements.extend(_unpack_u8_buffer(env_cand.placement_view())[:n])
        total_combats += int(getattr(env_cand, "total_combats_simulated", 0))

        # --- Gen-0 Player-View legal-mask baseline rollout (EXACT SAME SEEDS & OPPONENTS!) ---
        try:
            env_base = tft_py.VecMacroEnv(str(data_dir), num_envs=n, base_seed=seed_here, auto_reset=False)
        except TypeError:
            env_base = tft_py.VecMacroEnv(str(data_dir), num_envs=n, base_seed=seed_here)
        if opponent_pool is not None:
            apply_opponent_pool_to_vec_env(env_base, opponent_pool)

        xp_this_round = [0] * n
        deploy_this_round = [0] * n
        steps = 0
        while steps < 2500:
            dbytes = _unpack_u8_buffer(env_base.done_view())[:n]
            if all(b != 0 for b in dbytes):
                break
            m_mv = memoryview(env_base.mask_view())
            o_mv = memoryview(env_base.obs_view())
            try:
                mbytes = m_mv.tobytes()
                obytes = o_mv.tobytes()
            finally:
                m_mv.release()
                o_mv.release()

            acts_b: list[tuple[int, int, int]] = []
            for i in range(n):
                if dbytes[i]:
                    acts_b.append((9, 0, 0))
                    continue
                off = i * ACTION_MASK_LEN
                if mbytes[off + 3]:
                    slot = next((k for k in range(4) if mbytes[off + 15 + k]), 0)
                    acts_b.append((3, slot, 0))
                elif mbytes[off + 8]:
                    orb = next((k for k in range(8) if mbytes[off + 2032 + k]), 0)
                    acts_b.append((8, orb, 0))
                elif mbytes[off + 0]:
                    slot = next((k for k in range(5) if mbytes[off + 10 + k]), 0)
                    acts_b.append((0, slot, 0))
                elif (
                    mbytes[off + 6]
                    and deploy_this_round[i] < 2
                    and struct.unpack_from("<f", obytes, (i * OBS_FLAT_LEN + 22) * 4)[0] > 0.5
                ):
                    chosen_move: Optional[tuple[int, int, int]] = None
                    for src in range(28, 37):
                        if mbytes[off + 56 + src]:
                            row_off = off + 93 + src * 37
                            for dst in range(0, 28):
                                if mbytes[row_off + dst]:
                                    chosen_move = (6, src, dst)
                                    break
                            if chosen_move is not None:
                                break
                    if chosen_move is not None:
                        deploy_this_round[i] += 1
                        acts_b.append(chosen_move)
                    else:
                        deploy_this_round[i] = 2
                        acts_b.append((9, 0, 0))
                elif mbytes[off + 7]:
                    eq: Optional[tuple[int, int, int]] = None
                    for it in range(15):
                        if mbytes[off + 1462 + it]:
                            row_off = off + 1477 + it * 37
                            for u in range(28):
                                if mbytes[row_off + u]:
                                    eq = (7, it, u)
                                    break
                            if eq is not None:
                                break
                    if eq is not None:
                        acts_b.append(eq)
                    else:
                        xp_this_round[i] = 0
                        deploy_this_round[i] = 0
                        acts_b.append((9, 0, 0))
                elif mbytes[off + 2] and xp_this_round[i] < 1:
                    xp_this_round[i] += 1
                    acts_b.append((2, 0, 0))
                else:
                    xp_this_round[i] = 0
                    deploy_this_round[i] = 0
                    acts_b.append((9, 0, 0))
            env_base.step_batch(acts_b)
            steps += 1

        base_placements.extend(_unpack_u8_buffer(env_base.placement_view())[:n])
        total_combats += int(getattr(env_base, "total_combats_simulated", 0))
        offset += n

    return cand_placements, base_placements, total_combats


class AuditAgent:
    """Independent G1–G5 Release Gate Keeper for AutoTFT M5 (`PLAN_v3.0.md` §9.1, §9.2)."""

    name = "AuditAgent"

    def __init__(
        self,
        repo_root: str | Path,
        data_dir: str | Path,
        bench_path: str | Path,
        *,
        memory: Optional[TypedResearchMemory] = None,
        tft_py_mod: Optional[Any] = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.data_dir = Path(data_dir)
        self.bench_path = Path(bench_path)
        self.memory = memory
        self._tft_py = tft_py_mod

    def _backend(self) -> Any:
        if self._tft_py is None:
            self._tft_py = import_tft_py()
        return self._tft_py

    def run_g2_with_policy_lock(
        self,
        candidate_policy: Any,
        *,
        checkpoint_path: Optional[str | Path] = None,
        num_fuzz_steps: int = 120,
        policy_verify_steps: int = 48,
        latency_budget_ms: float = DEFAULT_G4_LATENCY_BUDGET_MS,
        seed: int = 2026,
    ) -> GateStageResult:
        """Runs `gates_g1_g4.run_g2_gate` PLUS strict `EntityTransformer` contract lock &
        zero-illegal-action verification on live `VecMacroEnv`."""
        t0 = time.perf_counter()
        backend = self._backend()
        stage, audit = run_g2_gate(
            self.data_dir,
            tft_py_mod=backend,
            num_fuzz_steps=num_fuzz_steps,
            require_rust_macro_env=True,
            seed=seed,
        )
        checks = list(stage.checks)
        canonical = build_canonical_contract_metadata(self.data_dir)
        expected_hash = str(canonical["vocab_hash"])
        expected_patch = str(canonical["patch"])

        # G2.M5.1: Policy contract lock metadata
        p_cv = int(getattr(candidate_policy, "contract_version", 0))
        p_hash = str(getattr(candidate_policy, "vocab_hash", ""))
        p_patch = str(getattr(candidate_policy, "patch", ""))
        p_obs = list(getattr(candidate_policy, "obs_shape", []))
        p_mask = int(getattr(candidate_policy, "action_mask_len", 0))

        validate_err: Optional[str] = None
        if hasattr(candidate_policy, "validate_contract"):
            try:
                candidate_policy.validate_contract(
                    expected_vocab_hash=expected_hash,
                    expected_patch=expected_patch,
                    expected_contract_version=OBS_CONTRACT_VERSION,
                    data_dir=self.data_dir,
                )
            except Exception as exc:
                validate_err = str(exc)

        lock_ok = (
            validate_err is None
            and p_cv == OBS_CONTRACT_VERSION
            and p_hash == expected_hash
            and p_patch == expected_patch
            and p_obs == [NUM_TOKENS, TOKEN_DIM]
            and p_mask == ACTION_MASK_LEN
        )
        checks.append(
            GateCheckResult(
                check_id="G2.M5_entity_transformer_contract_lock",
                name="EntityTransformer Checkpoint G2 Contract & Vocab Hash Lock",
                passed=lock_ok,
                detail=(
                    f"model={getattr(candidate_policy, 'model_id', '?')}, "
                    f"cv={p_cv} (==1), vocab_hash={p_hash} (=={expected_hash}), "
                    f"obs_shape={p_obs} (==[75, 32]), mask_len={p_mask} (==2040)"
                    + (f" | err={validate_err}" if validate_err else "")
                ),
                metrics={
                    "contract_version": p_cv,
                    "vocab_hash": p_hash,
                    "expected_vocab_hash": expected_hash,
                    "patch": p_patch,
                    "obs_shape": p_obs,
                    "action_mask_len": p_mask,
                    "validate_error": validate_err,
                },
            )
        )

        # G2.M5.2: Live VecMacroEnv 0 illegal actions & < 30ms latency
        env = backend.VecMacroEnv(str(self.data_dir), num_envs=1, base_seed=seed + 55)
        illegal_count = 0
        latencies: list[float] = []
        steps_ok = 0
        err_msgs: list[str] = []
        for s in range(max(1, policy_verify_steps)):
            if _unpack_u8_buffer(env.done_view())[0] != 0:
                env.reset_batch(seed + 100 + s)
            obs = _unpack_f32_buffer(env.obs_view())[:OBS_FLAT_LEN]
            mask = _unpack_u8_buffer(env.mask_view())[:ACTION_MASK_LEN]
            st0 = time.perf_counter()
            out = candidate_policy.select_action(obs, mask, deterministic=True)
            el_ms = (time.perf_counter() - st0) * 1000.0
            latencies.append(max(el_ms, float(out.get("latency_ms", el_ms))))
            act = tuple(out["action"])
            if not _is_action_legal_in_mask(act, mask):
                illegal_count += 1
                err_msgs.append(f"step {s}: illegal masked action {act}")
                act = _choose_fast_legal_expert_action(mask)
            try:
                env.step_batch([act])
                steps_ok += 1
            except Exception as exc:
                illegal_count += 1
                err_msgs.append(f"step {s}: Rust rejected {act}: {exc}")
                env.step_batch([_choose_fast_legal_expert_action(mask)])

        mean_ms, p50_ms, p95_ms, p99_ms, max_ms = summarize_latencies(latencies)
        live_ok = illegal_count == 0 and p95_ms < latency_budget_ms and steps_ok == policy_verify_steps
        checks.append(
            GateCheckResult(
                check_id="G2.M5_zero_illegal_actions_live",
                name="EntityTransformer Live VecMacroEnv Zero Illegal Actions & <30ms Inference",
                passed=live_ok,
                detail=(
                    f"verified={steps_ok}/{policy_verify_steps} steps, illegal_actions={illegal_count}, "
                    f"mean={mean_ms:.3f}ms, p95={p95_ms:.3f}ms, max={max_ms:.3f}ms (<{latency_budget_ms}ms)"
                ),
                metrics={
                    "steps_verified": steps_ok,
                    "illegal_actions": illegal_count,
                    "latency_mean_ms": round(mean_ms, 4),
                    "latency_p50_ms": round(p50_ms, 4),
                    "latency_p95_ms": round(p95_ms, 4),
                    "latency_p99_ms": round(p99_ms, 4),
                    "latency_max_ms": round(max_ms, 4),
                    "errors": err_msgs[:5],
                },
            )
        )

        # G2.M5.3: Optional checkpoint reload lock verification
        if checkpoint_path is not None and Path(checkpoint_path).is_file():
            reload_ok = False
            reload_detail = ""
            try:
                from autotft_rl import EntityTransformerPolicy  # type: ignore

                reloaded = EntityTransformerPolicy.load_checkpoint(
                    checkpoint_path,
                    expected_vocab_hash=expected_hash,
                    expected_patch=expected_patch,
                    data_dir=self.data_dir,
                    tft_py_mod=backend,
                )
                reload_ok = (
                    reloaded.vocab_hash == expected_hash
                    and reloaded.patch == expected_patch
                    and reloaded.contract_version == OBS_CONTRACT_VERSION
                )
                reload_detail = (
                    f"Reloaded `{Path(checkpoint_path).name}` cleanly with locked vocab_hash={reloaded.vocab_hash}"
                )
            except Exception as exc:
                reload_detail = f"Checkpoint reload failed: {exc}"
            checks.append(
                GateCheckResult(
                    check_id="G2.M5_checkpoint_reload_lock",
                    name="Saved Checkpoint Reload & G2 Contract Lock Verification",
                    passed=reload_ok,
                    detail=reload_detail,
                    metrics={"checkpoint_path": str(checkpoint_path)},
                )
            )

        merged_metrics = dict(stage.metrics)
        merged_metrics["policy_contract_lock"] = lock_ok
        merged_metrics["policy_illegal_actions"] = illegal_count
        merged_metrics["policy_latency_mean_ms"] = round(mean_ms, 4)
        merged_metrics["policy_latency_p95_ms"] = round(p95_ms, 4)
        merged_metrics["policy_latency_max_ms"] = round(max_ms, 4)

        return GateStageResult(
            gate_id="G2",
            gate_name="Contract, Checkpoint Lock & Zero-Illegal-Action Gate",
            passed=all(c.passed for c in checks),
            duration_sec=time.perf_counter() - t0,
            checks=checks,
            metrics=merged_metrics,
        )

    def run_full_g1_to_g5_audit(
        self,
        candidate_policy: Any,
        out_dir: str | Path,
        *,
        baseline_policy: Optional[Any] = None,
        opponent_pool: Optional[RealityCalibratedOpponentPool] = None,
        checkpoint_path: Optional[str | Path] = None,
        bridge_dir_for_g5: Optional[str | Path] = None,
        live_combat_truth_corpus: Optional[str | Path] = None,
        iteration: int = 1,
        run_cargo_test: bool = True,
        stress_combats: int = 100_000,
        g2_fuzz_steps: int = 120,
        g3_num_games: int = 2000,
        g3_batch_size: int = 128,
        g3_base_seed: int = 300_000,
        g3_alpha: float = 0.05,
        g4_min_accuracy: float = 0.90,
        g4_latency_budget_ms: float = DEFAULT_G4_LATENCY_BUDGET_MS,
        g4_max_cases_per_category: Optional[int] = None,
        g4_require_exact_1000: bool = True,
        g4_solver: Optional[TftBenchSolver] = None,
        g5_num_runs: int = 1000,
        g5_max_corpus: int = 0,
        work_order: Optional[WorkOrder] = None,
    ) -> tuple[FullFiveGateAudit, AgentReport]:
        """Executes ALL FIVE gates (G1, G2, G3, G4, G5) on `candidate_policy`."""
        t0 = time.perf_counter()
        ts = utc_now_iso()
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        backend = self._backend()
        model_id = str(getattr(candidate_policy, "model_id", f"TFT-A{iteration}"))
        manifest = json.loads((self.data_dir / "manifest.json").read_text(encoding="utf-8"))
        patch = str(manifest.get("patch", "19.1b"))

        # --- G1: Release Build, Cross-Thread Determinism & 100k Stress ---
        g1 = run_g1_gate(
            repo_root=self.repo_root,
            data_dir=self.data_dir,
            run_cargo_test=run_cargo_test,
            stress_combats=stress_combats,
            sim_backend=backend,
        )

        # --- G2: Contract Lock + EntityTransformer Weights & 0 Illegal Actions ---
        g2 = self.run_g2_with_policy_lock(
            candidate_policy,
            checkpoint_path=checkpoint_path,
            num_fuzz_steps=g2_fuzz_steps,
            latency_budget_ms=g4_latency_budget_ms,
        )

        # --- G3: >= 2,000-Game Fair Paired A/B Comparison on Frozen VecMacroEnv ---
        opp_profiles = opponent_pool.to_rust_opponent_mix() if opponent_pool is not None else None
        if baseline_policy is not None:
            from autotft_rl import run_paired_policy_comparison  # type: ignore

            base_label = str(getattr(baseline_policy, "model_id", "baseline_policy"))
            paired = run_paired_policy_comparison(
                candidate_policy,
                baseline_policy,
                self.data_dir,
                num_games=g3_num_games,
                base_seed=g3_base_seed,
                opponent_profiles=opp_profiles,
                batch_size=g3_batch_size,
                deterministic=True,
                alpha=g3_alpha,
                tft_py_mod=backend,
            )
            cand_places = [int(p) for p in paired["candidate_placements"]]
            base_places = [int(p) for p in paired["baseline_placements"]]
        else:
            base_label = "VecMacroEnv(gen0_mask_baseline)"
            try:
                from autotft_rl import run_paired_policy_comparison  # type: ignore

                paired = run_paired_policy_comparison(
                    candidate_policy,
                    "gen0_mask_baseline",
                    self.data_dir,
                    num_games=g3_num_games,
                    base_seed=g3_base_seed,
                    opponent_profiles=opp_profiles,
                    batch_size=g3_batch_size,
                    deterministic=True,
                    alpha=g3_alpha,
                    tft_py_mod=backend,
                )
                cand_places = [int(p) for p in paired["candidate_placements"]]
                base_places = [int(p) for p in paired["baseline_placements"]]
            except Exception:
                cand_places, base_places, _ = _run_policy_vs_gen0_paired_vec_macro_env(
                    self.data_dir,
                    candidate_policy,
                    num_games=g3_num_games,
                    base_seed=g3_base_seed,
                    tft_py=backend,
                    opponent_pool=opponent_pool,
                    batch_size=g3_batch_size,
                    deterministic=True,
                )

        g3 = run_g3_gate(
            num_games=g3_num_games,
            min_games=g3_num_games,
            alpha=g3_alpha,
            base_seed=g3_base_seed,
            candidate_placements=cand_places,
            baseline_placements=base_places,
            candidate_label=model_id,
            baseline_label=base_label,
        )

        # --- G4: TFTBench 1,000 Cases >= 90.0% & < 30ms via DualBrainTftBenchSolver ---
        active_solver = g4_solver
        if active_solver is None:
            try:
                from autotft_rl.tftbench_agent import DualBrainTftBenchSolver  # type: ignore

                active_solver = DualBrainTftBenchSolver(
                    self.data_dir,
                    policy=candidate_policy,
                    use_sim=True,
                    winrate_seeds=64,
                    positioning_seeds=24,
                    positioning_tiebreak_seeds=24,
                    sim_backend=backend,
                    solver_name=f"DualBrainTftBenchSolver({model_id})",
                )
            except Exception:
                active_solver = TftBenchBaselineSolver(
                    self.data_dir,
                    use_sim=True,
                    sim_backend=backend,
                    solver_name=f"TftBenchBaselineSolver({model_id})",
                )

        g4, tftbench_eval = run_g4_gate(
            data_dir=self.data_dir,
            bench_path=self.bench_path,
            solver=active_solver,
            min_accuracy=g4_min_accuracy,
            latency_budget_ms=g4_latency_budget_ms,
            max_cases_per_category=g4_max_cases_per_category,
            require_exact_1000=g4_require_exact_1000,
            sim_backend=backend,
        )

        # --- G5: Reality Alignment Gate against Live GUI Combat Ground Truth ---
        g5_t0 = time.perf_counter()
        g5_dir = out_path / "g5_audit"
        resolved_bridge_dir = (
            Path(bridge_dir_for_g5)
            if bridge_dir_for_g5 is not None
            else (self.repo_root / "data" / "m3_artifacts")
        )
        g5_result = run_g5_gate(
            data_dir=self.data_dir,
            bridge_dir=resolved_bridge_dir,
            out_dir=g5_dir,
            num_runs=g5_num_runs,
            calibrated_config_out=g5_dir / "g5_calibrated_config.json",
            max_corpus=g5_max_corpus,
            sim_backend=backend,
        )

        g5_checks = list(g5_result.checks)
        live_corpus_summary: dict[str, Any] = {}
        if live_combat_truth_corpus is not None:
            lpath = Path(live_combat_truth_corpus)
            corpus_dir = lpath.parent if lpath.is_file() else lpath
            live_truths = load_combat_truth_corpus(corpus_dir)
            if g5_max_corpus > 0 and len(live_truths) > g5_max_corpus:
                live_truths = live_truths[:g5_max_corpus]
            if live_truths:
                cal_cfg_file = Path(g5_result.calibrated_config_path)
                cal_overrides = (
                    json.loads(cal_cfg_file.read_text(encoding="utf-8"))
                    if cal_cfg_file.is_file()
                    else None
                )
                live_evals = [
                    evaluate_matchup_g5(
                        data_dir=self.data_dir,
                        truth=tr,
                        num_runs=min(g5_num_runs, 256),
                        base_seed=40260 + idx * 97,
                        config_overrides=cal_overrides,
                        sim_backend=backend,
                    )
                    for idx, tr in enumerate(live_truths[:25])
                ]
                live_tickets = detect_divergences(
                    live_evals, data_dir=self.data_dir, ticket_prefix="G5-M5LIVE"
                )
                live_win_ci = sum(1 for e in live_evals if e.winner_consistent) / len(live_evals)
                live_ok = live_win_ci >= 0.88 and len(live_tickets) == 0
                live_corpus_summary = {
                    "combats_checked": len(live_evals),
                    "winner_ci_consistency": round(live_win_ci, 4),
                    "ood_tickets": len(live_tickets),
                    "passed": live_ok,
                }
                g5_checks.append(
                    GateCheckResult(
                        check_id="G5.5_m5_live_dual_brain_corpus",
                        name="M5 Live Dual-Brain Combat Corpus Reality Alignment",
                        passed=live_ok,
                        detail=(
                            f"checked={len(live_evals)} fresh Dual-Brain combats, "
                            f"winner_CI={live_win_ci:.4f} (>=0.88), ood_tickets={len(live_tickets)} (==0)"
                        ),
                        metrics=live_corpus_summary,
                    )
                )

        g5_stage = GateStageResult(
            gate_id="G5",
            gate_name="Reality Alignment Gate",
            passed=all(c.passed for c in g5_checks),
            duration_sec=time.perf_counter() - g5_t0,
            checks=g5_checks,
            metrics={
                "winner_ci_consistency": round(g5_result.winner_ci_consistency, 6),
                "first_cast_ci_consistency": round(g5_result.first_cast_ci_consistency, 6),
                "first_cast_mae_sec": round(g5_result.first_cast_mae_sec, 6),
                "clean_ood_ticket_count": g5_result.clean_ood_ticket_count,
                "ood_probe_ticket_count": g5_result.ood_probe_ticket_count,
                "live_corpus_summary": live_corpus_summary,
            },
        )

        gates = {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5_stage}
        overall_passed = all(g.passed for g in gates.values())

        audit_bundle = FullFiveGateAudit(
            model_id=model_id,
            patch=patch,
            timestamp=ts,
            passed=overall_passed,
            gates=gates,
            tftbench_eval=tftbench_eval,
            g5_result=g5_result,
            live_corpus_g5_summary=live_corpus_summary,
            duration_sec=time.perf_counter() - t0,
        )

        # Persist audit JSON & append hash-chained verdicts to TypedResearchMemory
        audit_json = out_path / f"audit_{model_id}_g1_g5.json"
        audit_json.write_text(
            json.dumps(audit_bundle.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        mem_ids: list[str] = []
        if self.memory is not None:
            for gid, st in gates.items():
                e = self.memory.append(
                    entry_type="gate_verdict",
                    patch=patch,
                    payload={"model_id": model_id, **st.to_dict()},
                    tags=["m5", gid.lower(), model_id.lower(), "passed" if st.passed else "failed"],
                    timestamp=ts,
                )
                mem_ids.append(e.entry_id)

        if work_order is not None:
            work_order.status = "COMPLETED" if overall_passed else "BLOCKED"

        pd = g3.metrics.get("paired_delta", {})
        agent_report = AgentReport(
            agent_name=self.name,
            timestamp=ts,
            iteration=iteration,
            status="OK" if overall_passed else "FAIL",
            summary=(
                f"G1–G5 audit for `{model_id}`: {'PASS' if overall_passed else 'FAIL'} | "
                f"G1={'PASS' if g1.passed else 'FAIL'}, G2={'PASS' if g2.passed else 'FAIL'}, "
                f"G3={'PASS' if g3.passed else 'FAIL'} (LPΔ={pd.get('mean_lp_delta', 0.0):+.2f}, p={pd.get('one_sided_p_value', 1.0):.5f}), "
                f"G4={'PASS' if g4.passed else 'FAIL'} (TFTBench={tftbench_eval.overall_accuracy:.2%}, p95={tftbench_eval.p95_ms:.2f}ms), "
                f"G5={'PASS' if g5_stage.passed else 'FAIL'} (winner_CI={g5_result.winner_ci_consistency:.3f})."
            ),
            work_order_id=work_order.order_id if work_order else None,
            metrics={
                "model_id": model_id,
                "passed": overall_passed,
                "gate_verdicts": {k: v.passed for k, v in gates.items()},
                "g3_mean_lp_delta": pd.get("mean_lp_delta"),
                "g3_one_sided_p": pd.get("one_sided_p_value"),
                "g4_tftbench_accuracy": round(tftbench_eval.overall_accuracy, 6),
                "g4_tftbench_p95_ms": round(tftbench_eval.p95_ms, 4),
                "g5_winner_ci": round(g5_result.winner_ci_consistency, 6),
            },
            artifacts={"audit_json_path": str(audit_json), "g5_dir": str(g5_dir)},
            memory_entry_ids=mem_ids,
        )
        return audit_bundle, agent_report


# ---------------------------------------------------------------------------
# Agent 6: DeploymentAgent
# ---------------------------------------------------------------------------


class DeploymentAgent:
    """Deploys promoted `TFT-A(k)` into `autotft_bridge.dual_brain_runner`, runs autonomous
    GUI ranked matches with health monitoring (0 crashes, 0 desyncs, §8.1 prep budget),
    archives feedback artifacts, and updates the Challenger Top-10 Leaderboard."""

    name = "DeploymentAgent"

    def __init__(
        self,
        data_dir: str | Path,
        *,
        memory: Optional[TypedResearchMemory] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.memory = memory

    def deploy_and_run_ranked_session(
        self,
        policy_or_checkpoint: Any,
        out_dir: str | Path,
        *,
        num_games: int = 20,
        base_seed: int = 2026,
        initial_lp: float = 1350.0,
        ladder_tracker: Optional[Any] = None,
        dual_brain_config: Optional[Any] = None,
        iteration: int = 1,
        verbose: bool = False,
        work_order: Optional[WorkOrder] = None,
    ) -> tuple[dict[str, Any], AgentReport]:
        """Runs autonomous Dual-Brain GUI ranked games and logs ladder + high-regret telemetry."""
        from autotft_bridge.dual_brain_runner import (  # type: ignore
            run_dual_brain_ranked_session,
        )

        ts = utc_now_iso()
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        session = run_dual_brain_ranked_session(
            policy_or_checkpoint,
            num_games=num_games,
            out_dir=out_path,
            base_seed=base_seed,
            data_dir=self.data_dir,
            config=dual_brain_config,
            initial_lp=initial_lp,
            ladder_tracker=ladder_tracker,
            verbose=verbose,
        )

        crashes = int(session.get("crash_count", 0))
        deadlocks = int(session.get("deadlock_count", 0))
        desyncs = int(session.get("desync_count", 0))
        pb_stats = dict(session.get("prep_budget_stats", {}))
        budget_ok = bool(
            pb_stats.get("all_windows_within_budget", pb_stats.get("within_all_budgets", False))
        )
        health_ok = (
            bool(session.get("passed", False))
            and crashes == 0
            and deadlocks == 0
            and desyncs == 0
            and budget_ok
        )

        ladder = dict(session.get("ranked_ladder", {}))
        model_id = str(session.get("model_id", getattr(policy_or_checkpoint, "model_id", "TFT-A")))
        patch = str(session.get("patch", "19.1b"))
        hr_stats = dict(session.get("high_regret_stats", {}))
        artifacts = dict(session.get("artifacts", {}))

        mem_ids: list[str] = []
        if self.memory is not None:
            e = self.memory.record_ranked_ladder(
                {
                    "iteration": iteration,
                    "model_id": model_id,
                    "patch": patch,
                    "games_completed": int(session.get("games_completed", 0)),
                    "crash_count": crashes,
                    "deadlock_count": deadlocks,
                    "desync_count": desyncs,
                    "prep_budget_ok": budget_ok,
                    "current_lp": float(ladder.get("current_lp", initial_lp)),
                    "peak_lp": float(ladder.get("peak_lp", initial_lp)),
                    "server_rank": int(ladder.get("server_rank", 50)),
                    "best_rank": int(ladder.get("best_rank", 50)),
                    "top10_achieved": bool(ladder.get("is_top10_challenger", False)),
                    "top4_rate": float(ladder.get("top4_rate", 0.0)),
                    "win_rate": float(ladder.get("win_rate", 0.0)),
                    "avg_placement": float(ladder.get("avg_placement", 4.5)),
                    "placement_distribution": ladder.get("placement_distribution", {}),
                },
                patch=patch,
            )
            mem_ids.append(e.entry_id)

        if work_order is not None:
            work_order.status = "COMPLETED" if health_ok else "BLOCKED"

        report = AgentReport(
            agent_name=self.name,
            timestamp=ts,
            iteration=iteration,
            status="OK" if health_ok else "FAIL",
            summary=(
                f"Deployed `{model_id}` for {session.get('games_completed', 0)} GUI ranked games: "
                f"crashes={crashes}, desyncs={desyncs}, prep_budget_ok={budget_ok}, "
                f"LP={ladder.get('current_lp', 0.0):.0f} (peak={ladder.get('peak_lp', 0.0):.0f}, "
                f"rank=#{ladder.get('server_rank', 50)}, top10={ladder.get('is_top10_challenger', False)}), "
                f"Top4={ladder.get('top4_rate', 0.0):.1%}, AvgPlace={ladder.get('avg_placement', 0.0):.2f}."
            ),
            work_order_id=work_order.order_id if work_order else None,
            metrics={
                "model_id": model_id,
                "games_completed": int(session.get("games_completed", 0)),
                "crash_count": crashes,
                "deadlock_count": deadlocks,
                "desync_count": desyncs,
                "prep_budget_ok": budget_ok,
                "ranked_ladder": ladder,
                "high_regret_stats": hr_stats,
                "inference_latency": session.get("inference_latency", {}),
            },
            artifacts=artifacts,
            memory_entry_ids=mem_ids,
        )
        return session, report
