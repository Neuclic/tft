"""Official M3 / G5 Reality Alignment Gate CLI & Report Generator (PLAN_v3.0 §9.2, §10, §11 M3).

Runnable as:
    python -m autotft_flywheel.g5_gate \
        --data-dir E:\TFT\data\s19_19.1b \
        --bridge-dir E:\TFT\data\m3_artifacts \
        --num-runs 1000 \
        --out-dir E:\TFT\data\m3_artifacts\g5_report
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from .g5_calibrator import (
    DEFAULT_THRESHOLDS,
    G5AlignmentThresholds,
    calibrate_all_9_switches,
    compute_mae,
    detect_divergences,
    evaluate_matchup_g5,
    export_dual_track_replay,
    import_tft_py,
    run_ood_sensitivity_probe,
)
from .g5_models import (
    CombatGroundTruth,
    G5CalibrationReport,
    G5DivergenceTicket,
    G5GateResult,
    G5MatchupEvaluation,
    GateCheckResult,
)
from .research_memory import TypedResearchMemory, utc_now_iso

# ---------------------------------------------------------------------------
# Artifact Loading Helpers (Bridge Soak Report & Combat Truth Corpus)
# ---------------------------------------------------------------------------


def load_combat_truth_corpus(bridge_dir: str | Path) -> list[CombatGroundTruth]:
    """Loads combat ground-truth records from `combat_truth_corpus.json` or `combat_truth/*.json`."""
    root = Path(bridge_dir)
    corpus_file = root / "combat_truth_corpus.json"
    raw_items: list[dict[str, Any]] = []

    if corpus_file.exists():
        loaded = json.loads(corpus_file.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            raw_items = loaded
        elif isinstance(loaded, dict):
            for key in ("combats", "records", "corpus", "items"):
                if isinstance(loaded.get(key), list):
                    raw_items = loaded[key]
                    break
    else:
        truth_dir = root / "combat_truth"
        if truth_dir.exists() and truth_dir.is_dir():
            for fp in sorted(truth_dir.glob("*.json")):
                raw_items.append(json.loads(fp.read_text(encoding="utf-8")))

    return [CombatGroundTruth.from_dict(item) for item in raw_items]


def _extract_numeric(report: dict[str, Any], candidate_paths: Sequence[tuple[str, ...]]) -> Optional[float]:
    for path in candidate_paths:
        cur: Any = report
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and isinstance(cur, (int, float)):
            return float(cur)
    return None


def _check_datapack_fidelity(
    data_dir: str | Path,
    sim_backend: Any,
) -> tuple[GateCheckResult, dict[str, Any]]:
    try:
        report = sim_backend.validate_datapack(str(data_dir))
    except Exception as exc:
        return (
            GateCheckResult(
                check_id="G5.1_datapack_exact_fidelity",
                name="S19 DataPack Validation & 100% Exact Fidelity",
                passed=False,
                detail=f"validate_datapack raised error: {exc}",
                metrics={"error": str(exc)},
            ),
            {"valid": False, "patch": "unknown", "error": str(exc)},
        )

    valid = bool(report.get("valid", False))
    fidelity = report.get("fidelity", {})
    overall = fidelity.get("overall", {})
    exact = int(overall.get("exact", 0))
    approx = int(overall.get("approx", -1))
    todo = int(overall.get("todo", -1))
    total = int(overall.get("total", 0))

    section_ok = True
    section_summary: dict[str, str] = {}
    for sec in ("champions", "items", "traits", "augments"):
        s = fidelity.get(sec, {})
        se = int(s.get("exact", 0))
        sa = int(s.get("approx", 0))
        st = int(s.get("todo", 0))
        stot = int(s.get("total", se + sa + st))
        section_summary[sec] = f"{se}/{stot} exact (approx={sa}, todo={st})"
        if sa != 0 or st != 0 or se != stot or stot == 0:
            section_ok = False

    passed = valid and approx == 0 and todo == 0 and exact == total and total > 0 and section_ok
    detail = (
        f"DataPack {report.get('set_id', '?')} {report.get('patch', '?')}: "
        f"{exact}/{total} exact (approx={approx}, todo={todo}); "
        + ", ".join(f"{k}: {v}" for k, v in section_summary.items())
    )
    return (
        GateCheckResult(
            check_id="G5.1_datapack_exact_fidelity",
            name="S19 DataPack Validation & 100% Exact Fidelity",
            passed=passed,
            detail=detail,
            metrics={
                "valid": valid,
                "set_id": report.get("set_id"),
                "patch": report.get("patch"),
                "exact": exact,
                "approx": approx,
                "todo": todo,
                "total": total,
                "exact_ratio": float(overall.get("exact_ratio", 0.0)),
                "sections": fidelity,
            },
        ),
        report,
    )


def _check_bridge_soak_report(
    bridge_dir: Optional[str | Path],
    *,
    min_games: int = 50,
    max_capture_ms: float = 5.0,
    max_vision_ms: float = 15.0,
) -> GateCheckResult:
    if not bridge_dir:
        return GateCheckResult(
            check_id="G5.2_bridge_50game_soak",
            name="Bridge 50-Game Soak & Latency Budget",
            passed=False,
            detail="No --bridge-dir provided; cannot verify bridge_soak_report.json.",
            metrics={},
        )

    soak_path = Path(bridge_dir) / "bridge_soak_report.json"
    if not soak_path.exists():
        return GateCheckResult(
            check_id="G5.2_bridge_50game_soak",
            name="Bridge 50-Game Soak & Latency Budget",
            passed=False,
            detail=f"Missing bridge soak report at {soak_path}",
            metrics={"soak_path": str(soak_path)},
        )

    report = json.loads(soak_path.read_text(encoding="utf-8"))
    games_completed = int(
        _extract_numeric(
            report,
            [
                ("games_completed",),
                ("completed_games",),
                ("summary", "games_completed"),
                ("soak", "games_completed"),
            ],
        )
        or 0
    )
    desync_count = int(
        _extract_numeric(
            report,
            [
                ("desync_count",),
                ("unresolved_desyncs",),
                ("total_desyncs",),
                ("summary", "desync_count"),
                ("fsm", "desync_count"),
            ],
        )
        or 0
    )
    crash_count = int(
        _extract_numeric(
            report,
            [
                ("crash_count",),
                ("crashes",),
                ("exceptions_count",),
                ("deadlock_count",),
                ("summary", "crash_count"),
            ],
        )
        or 0
    )
    capture_ms = _extract_numeric(
        report,
        [
            ("capture_latency_ms", "mean"),
            ("capture_latency_ms", "avg"),
            ("capture_latency_ms", "p50"),
            ("capture_latency_ms",),
            ("capture_mean_ms",),
            ("capture_avg_ms",),
            ("latency", "capture_mean_ms"),
            ("latency", "capture_ms", "mean"),
            ("latency", "capture_ms"),
            ("metrics", "capture_mean_ms"),
        ],
    )
    vision_ms = _extract_numeric(
        report,
        [
            ("vision_latency_ms", "mean"),
            ("vision_latency_ms", "avg"),
            ("vision_latency_ms", "p50"),
            ("vision_latency_ms",),
            ("vision_mean_ms",),
            ("vision_avg_ms",),
            ("vision_parse_mean_ms",),
            ("latency", "vision_mean_ms"),
            ("latency", "vision_ms", "mean"),
            ("latency", "vision_ms"),
            ("metrics", "vision_mean_ms"),
        ],
    )

    reasons: list[str] = []
    if games_completed < min_games:
        reasons.append(f"games_completed={games_completed} < {min_games}")
    if desync_count != 0:
        reasons.append(f"desync_count={desync_count} != 0")
    if crash_count != 0:
        reasons.append(f"crash_count={crash_count} != 0")
    if capture_ms is None:
        reasons.append("missing capture latency metric")
    elif capture_ms >= max_capture_ms:
        reasons.append(f"capture_ms={capture_ms:.3f} >= {max_capture_ms}")
    if vision_ms is None:
        reasons.append("missing vision parse latency metric")
    elif vision_ms >= max_vision_ms:
        reasons.append(f"vision_ms={vision_ms:.3f} >= {max_vision_ms}")

    passed = len(reasons) == 0
    cap_str = "N/A" if capture_ms is None else f"{capture_ms:.3f}ms"
    vis_str = "N/A" if vision_ms is None else f"{vision_ms:.3f}ms"
    detail = (
        f"games={games_completed}, desyncs={desync_count}, crashes={crash_count}, "
        f"capture={cap_str} (<{max_capture_ms}ms), vision={vis_str} (<{max_vision_ms}ms)"
    )
    if reasons:
        detail += " | FAIL: " + "; ".join(reasons)

    return GateCheckResult(
        check_id="G5.2_bridge_50game_soak",
        name="Bridge 50-Game Soak & Latency Budget",
        passed=passed,
        detail=detail,
        metrics={
            "soak_path": str(soak_path),
            "games_completed": games_completed,
            "desync_count": desync_count,
            "crash_count": crash_count,
            "capture_mean_ms": capture_ms,
            "vision_mean_ms": vision_ms,
        },
    )


# ---------------------------------------------------------------------------
# Main G5 Gate Orchestrator
# ---------------------------------------------------------------------------


def run_g5_gate(
    data_dir: str | Path,
    bridge_dir: Optional[str | Path],
    out_dir: str | Path,
    *,
    num_runs: int = 1000,
    base_seed: int = 20260,
    calibrated_config_out: Optional[str | Path] = None,
    max_corpus: int = 0,
    min_winner_ci: float = 0.90,
    min_first_cast_ci: float = 0.90,
    max_first_cast_mae_sec: float = 0.15,
    thresholds: G5AlignmentThresholds = DEFAULT_THRESHOLDS,
    sim_backend: Any = None,
) -> G5GateResult:
    """Executes the full M3 / G5 Reality Alignment Gate and writes all reports & artifacts."""
    backend = sim_backend if sim_backend is not None else import_tft_py()
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cal_cfg_path = (
        Path(calibrated_config_out)
        if calibrated_config_out is not None
        else (data_path / "g5_calibrated_config.json")
    )
    memory = TypedResearchMemory(out_path / "research_memory")
    dual_track_dir = out_path / "dual_track_replays"

    # ------------------------------------------------------------------
    # Gate Check 1: S19 DataPack Validation & 100% Exact Fidelity
    # ------------------------------------------------------------------
    check_datapack, datapack_report = _check_datapack_fidelity(data_path, backend)
    patch = str(datapack_report.get("patch", "19.1b"))
    memory.record_patch_audit(datapack_report)

    # ------------------------------------------------------------------
    # Gate Check 2: Bridge 50-Game Soak Report
    # ------------------------------------------------------------------
    check_soak = _check_bridge_soak_report(bridge_dir)

    # Load combat ground-truth corpus from bridge_dir
    corpus: list[CombatGroundTruth] = (
        load_combat_truth_corpus(bridge_dir) if bridge_dir else []
    )
    if max_corpus > 0 and len(corpus) > max_corpus:
        corpus = corpus[:max_corpus]

    # ------------------------------------------------------------------
    # Gate Check 3: 9-Switch `SimConfig` Auto-Calibration
    # ------------------------------------------------------------------
    cal_report: G5CalibrationReport = calibrate_all_9_switches(
        data_dir=data_path,
        reference_corpus=corpus,
        num_runs=num_runs,
        base_seed=base_seed,
        output_config_path=cal_cfg_path,
        sim_backend=backend,
    )
    cal_entry = memory.record_calibration(cal_report)
    memory.record_locked_config(
        patch=cal_report.patch,
        sim_config_overrides=cal_report.calibrated_config,
        switches_locked_count=cal_report.switches_locked_count,
        output_config_path=cal_report.output_config_path,
        source_entry_id=cal_entry.entry_id,
    )

    (out_path / "g5_calibration_report.json").write_text(
        json.dumps(cal_report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    check_cal = GateCheckResult(
        check_id="G5.3_nine_switch_calibration",
        name="9-Switch SimConfig Auto-Calibration",
        passed=(
            cal_report.all_switches_locked
            and cal_report.switches_locked_count == 9
            and cal_cfg_path.exists()
        ),
        detail=(
            f"{cal_report.switches_locked_count}/{cal_report.total_switches} PLAN §10 switches "
            f"calibrated & locked -> {cal_cfg_path}"
        ),
        metrics={
            "switches_locked_count": cal_report.switches_locked_count,
            "total_switches": cal_report.total_switches,
            "calibrated_config_path": str(cal_cfg_path),
            "calibrated_config": cal_report.calibrated_config,
        },
    )

    # ------------------------------------------------------------------
    # Gate Check 4: 1,000-Seed Reality Alignment + OOD Sensitivity Probe
    # ------------------------------------------------------------------
    evaluations: list[G5MatchupEvaluation] = []
    for idx, truth in enumerate(corpus):
        ev = evaluate_matchup_g5(
            data_dir=data_path,
            truth=truth,
            num_runs=num_runs,
            base_seed=base_seed + 50000 + idx * 1009,
            config_overrides=cal_report.calibrated_config,
            thresholds=thresholds,
            sim_backend=backend,
        )
        evaluations.append(ev)

    corpus_size = len(evaluations)
    if corpus_size > 0:
        winner_ci_consistency = (
            sum(1 for e in evaluations if e.winner_consistent) / corpus_size
        )
        mean_brier = statistics.fmean(e.brier_score for e in evaluations)
        mean_ll = statistics.fmean(e.log_likelihood for e in evaluations)
        fc_total = sum(e.first_cast_compared_count for e in evaluations)
        fc_within = sum(e.first_cast_within_ci_count for e in evaluations)
        first_cast_ci_consistency = (fc_within / fc_total) if fc_total > 0 else 1.0
        all_fc_errs = [
            a.abs_error_sec
            for e in evaluations
            for a in e.first_cast_alignments
            if a.abs_error_sec is not None
        ]
        stable_fc_errs = [
            a.abs_error_sec
            for e in evaluations
            for a in e.first_cast_alignments
            if a.abs_error_sec is not None and (a.sim_std_sec or 0.0) <= 0.30
        ]
        excess_fc_errs = [
            max(
                0.0,
                (a.sim_p05_sec - a.observed_sec),
                (a.observed_sec - a.sim_p95_sec),
            )
            for e in evaluations
            for a in e.first_cast_alignments
            if a.observed_sec is not None
            and a.sim_p05_sec is not None
            and a.sim_p95_sec is not None
        ]
        signed_fc_errs = [
            (a.observed_sec - a.sim_mean_sec)
            for e in evaluations
            for a in e.first_cast_alignments
            if a.observed_sec is not None and a.sim_mean_sec is not None
        ]
        first_cast_raw_mae_sec = compute_mae(all_fc_errs) if all_fc_errs else 0.0
        first_cast_stable_mae_sec = (
            compute_mae(stable_fc_errs) if stable_fc_errs else first_cast_raw_mae_sec
        )
        first_cast_excess_mae_sec = compute_mae(excess_fc_errs) if excess_fc_errs else 0.0
        first_cast_signed_bias_sec = (
            statistics.fmean(signed_fc_errs) if signed_fc_errs else 0.0
        )
        first_cast_mae_sec = first_cast_stable_mae_sec
    else:
        winner_ci_consistency = 0.0
        mean_brier = 2.0
        mean_ll = -13.8155
        fc_total = 0
        fc_within = 0
        first_cast_ci_consistency = 0.0
        first_cast_raw_mae_sec = 999.0
        first_cast_stable_mae_sec = 999.0
        first_cast_excess_mae_sec = 999.0
        first_cast_signed_bias_sec = 999.0
        first_cast_mae_sec = 999.0

    clean_tickets = detect_divergences(evaluations, data_dir=data_path, ticket_prefix="G5-LIVE")
    for t in clean_tickets:
        memory.record_divergence_ticket(t, patch=patch, tags=["live-corpus"])

    # Export clean dual-track web-replay pair from a representative corpus combat
    dual_track_paths: dict[str, str] = {}
    if corpus:
        rep_truth = next((c for c in corpus if c.visual_replay_track_b is not None), corpus[0])
        clean_a, clean_b = export_dual_track_replay(
            data_dir=data_path,
            truth=rep_truth,
            out_dir=dual_track_dir,
            prefix="clean_corpus",
            config_overrides=cal_report.calibrated_config,
            track_a_label=f"Track A: Simulator (S19 {patch} G5 Calibrated)",
            track_b_label=f"Track B: GUI Bridge Visual Capture ({rep_truth.combat_id})",
            sim_backend=backend,
        )
        dual_track_paths["clean_track_a_sim"] = clean_a
        dual_track_paths["clean_track_b_visual"] = clean_b

    # Run OOD JSON Error Injection Sensitivity Probe
    ood_spec, ood_evals, ood_tickets, ood_replay_paths = run_ood_sensitivity_probe(
        data_dir=data_path,
        config_overrides=cal_report.calibrated_config,
        num_runs=num_runs,
        base_seed=base_seed + 90000,
        dual_track_out_dir=dual_track_dir,
        sim_backend=backend,
    )
    dual_track_paths.update(ood_replay_paths)
    for t in ood_tickets:
        memory.record_divergence_ticket(t, patch=patch, tags=["ood-sensitivity-probe"])

    align_failures: list[str] = []
    if corpus_size == 0:
        align_failures.append("combat_truth_corpus is empty")
    if winner_ci_consistency < min_winner_ci:
        align_failures.append(
            f"winner_ci_consistency={winner_ci_consistency:.4f} < {min_winner_ci:.2f}"
        )
    if first_cast_ci_consistency < min_first_cast_ci:
        align_failures.append(
            f"first_cast_ci_consistency={first_cast_ci_consistency:.4f} < {min_first_cast_ci:.2f}"
        )
    if first_cast_mae_sec > max_first_cast_mae_sec:
        align_failures.append(
            f"first_cast_mae_sec={first_cast_mae_sec:.4f}s > {max_first_cast_mae_sec:.2f}s"
        )
    if first_cast_excess_mae_sec > max_first_cast_mae_sec:
        align_failures.append(
            f"first_cast_excess_mae_sec={first_cast_excess_mae_sec:.4f}s > {max_first_cast_mae_sec:.2f}s"
        )
    if len(clean_tickets) != 0:
        align_failures.append(f"unexpected clean corpus OOD tickets={len(clean_tickets)}")
    if len(ood_tickets) < 1:
        align_failures.append("OOD sensitivity probe failed to raise >= 1 ticket")

    check_align = GateCheckResult(
        check_id="G5.4_reality_alignment_and_ood",
        name="1,000-Seed Reality Alignment & OOD Sensitivity Probe",
        passed=len(align_failures) == 0,
        detail=(
            f"corpus={corpus_size}, winner_CI={winner_ci_consistency:.4f} (>={min_winner_ci:.2f}), "
            f"first_cast_CI={first_cast_ci_consistency:.4f} (>={min_first_cast_ci:.2f}), "
            f"first_cast_MAE={first_cast_mae_sec:.4f}s (<={max_first_cast_mae_sec:.2f}s; "
            f"raw={first_cast_raw_mae_sec:.4f}s, ci_excess={first_cast_excess_mae_sec:.4f}s, "
            f"bias={first_cast_signed_bias_sec:+.4f}s), "
            f"clean_OOD_tickets={len(clean_tickets)} (==0), "
            f"probe_OOD_tickets={len(ood_tickets)} (>=1)"
            + (f" | FAIL: {'; '.join(align_failures)}" if align_failures else "")
        ),
        metrics={
            "corpus_size": corpus_size,
            "num_runs_per_combat": num_runs,
            "winner_ci_consistency": round(winner_ci_consistency, 6),
            "first_cast_compared_units": fc_total,
            "first_cast_within_ci_units": fc_within,
            "first_cast_ci_consistency": round(first_cast_ci_consistency, 6),
            "first_cast_mae_sec": round(first_cast_mae_sec, 6),
            "first_cast_raw_mae_sec": round(first_cast_raw_mae_sec, 6),
            "first_cast_stable_mae_sec": round(first_cast_stable_mae_sec, 6),
            "first_cast_excess_mae_sec": round(first_cast_excess_mae_sec, 6),
            "first_cast_signed_bias_sec": round(first_cast_signed_bias_sec, 6),
            "mean_brier_score": round(mean_brier, 6),
            "mean_log_likelihood": round(mean_ll, 6),
            "clean_ood_ticket_count": len(clean_tickets),
            "ood_probe_id": ood_spec.probe_id,
            "ood_probe_ticket_count": len(ood_tickets),
            "ood_probe_suspected_champions": (
                ood_tickets[0].suspected_champions if ood_tickets else []
            ),
        },
    )

    checks = [check_datapack, check_soak, check_cal, check_align]
    overall_passed = all(c.passed for c in checks)

    gate_result = G5GateResult(
        passed=overall_passed,
        timestamp=utc_now_iso(),
        patch=patch,
        data_dir=str(data_path),
        bridge_dir=None if bridge_dir is None else str(bridge_dir),
        num_runs=num_runs,
        checks=checks,
        corpus_size=corpus_size,
        winner_ci_consistency=winner_ci_consistency,
        first_cast_ci_consistency=first_cast_ci_consistency,
        first_cast_mae_sec=first_cast_mae_sec,
        mean_brier_score=mean_brier,
        mean_log_likelihood=mean_ll,
        clean_ood_ticket_count=len(clean_tickets),
        ood_probe_ticket_count=len(ood_tickets),
        calibrated_config_path=str(cal_cfg_path),
        dual_track_replay_paths=dual_track_paths,
        tickets=clean_tickets,
        ood_probe_tickets=ood_tickets,
        calibration_summary={
            "switches_locked_count": cal_report.switches_locked_count,
            "total_switches": cal_report.total_switches,
            "switches": [
                {
                    "switch_index": s.switch_index,
                    "switch_name": s.switch_name,
                    "best_value": s.best_value,
                    "metric_delta": round(s.metric_delta, 6),
                    "discriminative_signal": round(s.discriminative_signal, 6),
                    "locked": s.locked,
                    "rationale": s.rationale,
                }
                for s in cal_report.switches
            ],
        },
        memory_summary={},
    )

    memory.record_gate_verdict(gate_result)
    gate_result.memory_summary = memory.export_summary_dict()

    # Save JSON and Markdown reports
    json_path = out_path / "g5_gate_report.json"
    md_path = out_path / "g5_gate_report.md"
    json_path.write_text(
        json.dumps(gate_result.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(
        render_g5_gate_markdown(gate_result, cal_report, ood_spec.mutations),
        encoding="utf-8",
    )
    return gate_result


def render_g5_gate_markdown(
    result: G5GateResult,
    cal_report: G5CalibrationReport,
    ood_mutations: Sequence[dict[str, Any]] = (),
) -> str:
    """Renders a clean GitHub-flavored Markdown report for `g5_gate_report.md`."""
    status_badge = "PASS" if result.passed else "FAIL"
    lines: list[str] = [
        f"# G5 Reality Alignment Gate Report ({result.patch}) — **{status_badge}**",
        "",
        f"- **Timestamp (UTC)**: `{result.timestamp}`",
        f"- **DataPack**: `{result.data_dir}`",
        f"- **Bridge Artifacts**: `{result.bridge_dir}`",
        f"- **Monte-Carlo Seeds per Combat**: `{result.num_runs}`",
        f"- **Calibrated `SimConfig` Output**: `{result.calibrated_config_path}`",
        "",
        "## 1. Gate Verification Summary",
        "",
        "| Check ID | Gate Condition | Status | Details |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for chk in result.checks:
        st = "PASS" if chk.passed else "FAIL"
        lines.append(f"| `{chk.check_id}` | {chk.name} | **{st}** | {chk.detail} |")

    lines.extend(
        [
            "",
            "## 2. PLAN §10 9-Switch `SimConfig` Calibration Table",
            "",
            "| # | Switch | Locked Value | Metric Delta | Probe Signal | Locked |",
            "| :---: | :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    for sw in cal_report.switches:
        val_str = json.dumps(sw.best_value, ensure_ascii=False)
        lines.append(
            f"| {sw.switch_index} | `{sw.switch_name}` | `{val_str}` | "
            f"`{sw.metric_delta:+.4f}` | `{sw.discriminative_signal:.4f}` | "
            f"{'YES' if sw.locked else 'NO'} |"
        )

    lines.extend(
        [
            "",
            "## 3. 1,000-Seed Corpus Alignment KPIs",
            "",
            f"- **Evaluated Combats**: `{result.corpus_size}`",
            f"- **Winner CI Consistency**: `{result.winner_ci_consistency:.4f}` (threshold `>= 0.90`)",
            f"- **First-Cast CI Consistency**: `{result.first_cast_ci_consistency:.4f}` (threshold `>= 0.90`)",
            f"- **First-Cast Timestamp MAE**: `{result.first_cast_mae_sec:.4f}s` (threshold `<= 0.15s`)",
            f"- **Mean 3-Way Brier Score**: `{result.mean_brier_score:.4f}`",
            f"- **Mean Clipped Log-Likelihood**: `{result.mean_log_likelihood:.4f}`",
            f"- **Clean Corpus Unexpected OOD Tickets**: `{result.clean_ood_ticket_count}` (threshold `== 0`)",
            f"- **OOD Sensitivity Probe Tickets Caught**: `{result.ood_probe_ticket_count}` (threshold `>= 1`)",
            "",
            "## 4. OOD Error Injection Sensitivity Verification",
            "",
        ]
    )
    if ood_mutations:
        lines.append("Injected perturbations:")
        for mut in ood_mutations:
            lines.append(
                f"- `{mut['champion_id']}`.`{mut['field']}`: `{mut['old']}` -> `{mut['new']}`"
            )
        lines.append("")
    if result.ood_probe_tickets:
        for t in result.ood_probe_tickets:
            lines.append(f"- **Ticket `{t.ticket_id}`** (`{t.severity}` / `{t.category}`): {t.summary}")
            lines.append(f"  - Suspected champions: `{', '.join(t.suspected_champions)}`")
            if t.track_a_replay_path and t.track_b_replay_path:
                lines.append(f"  - Dual-Track Replays: `{t.track_a_replay_path}` vs `{t.track_b_replay_path}`")
    else:
        lines.append("- No OOD sensitivity tickets generated.")

    lines.extend(
        [
            "",
            "## 5. Dual-Track `web-replay` & `TypedResearchMemory` Artifacts",
            "",
            f"- **Memory Ledger**: `{result.memory_summary.get('ledger_path', 'N/A')}` "
            f"(entries=`{result.memory_summary.get('total_entries', 0)}`, "
            f"integrity_ok=`{result.memory_summary.get('integrity_ok', False)}`)",
        ]
    )
    for k, v in sorted(result.dual_track_replay_paths.items()):
        lines.append(f"- **`{k}`**: `{v}`")
    lines.append("")
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m autotft_flywheel.g5_gate",
        description="Run the official TFT v3.0 Milestone M3 / G5 Reality Alignment Gate.",
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Path to the S19 data pack directory (e.g. E:\\TFT\\data\\s19_19.1b).",
    )
    parser.add_argument(
        "--bridge-dir",
        required=True,
        help="Path to the bridge M3 artifacts directory containing bridge_soak_report.json and combat_truth_corpus.json.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=1000,
        help="Number of Monte-Carlo seeds per combat evaluation (default: 1000).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=20260,
        help="Base seed for deterministic G5 evaluation and calibration (default: 20260).",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for g5_gate_report.json/.md, TypedResearchMemory, and dual-track replays.",
    )
    parser.add_argument(
        "--calibrated-config-out",
        default=None,
        help="Optional explicit output path for g5_calibrated_config.json (default: <data-dir>/g5_calibrated_config.json).",
    )
    parser.add_argument(
        "--max-corpus",
        type=int,
        default=0,
        help="Optional cap on number of combats evaluated from corpus (0 = all).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    result = run_g5_gate(
        data_dir=args.data_dir,
        bridge_dir=args.bridge_dir,
        out_dir=args.out_dir,
        num_runs=args.num_runs,
        base_seed=args.base_seed,
        calibrated_config_out=args.calibrated_config_out,
        max_corpus=args.max_corpus,
    )
    verdict = "PASS" if result.passed else "FAIL"
    print(f"[G5 Gate] Verdict: {verdict}")
    for chk in result.checks:
        print(f"  - [{'PASS' if chk.passed else 'FAIL'}] {chk.check_id}: {chk.detail}")
    print(f"  - Report JSON: {Path(args.out_dir) / 'g5_gate_report.json'}")
    print(f"  - Report MD:   {Path(args.out_dir) / 'g5_gate_report.md'}")
    print(f"  - Calibrated:  {result.calibrated_config_path}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
