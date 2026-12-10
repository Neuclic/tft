"""Automated G1–G4 Verification Gate Pipeline & TypedResearchMemory Integration
(`PLAN_v3.0.md` §7.3, §9.2, §11 M4).

Implements all four M4 release verification gates in pure Python 3.11 stdlib + `tft_py`:
- **G1 (`run_g1_gate`)**: Build (`cargo test --release` with automatic Windows
  `rust-lld` + `~/.xwin` linker detection), cross-thread same-seed hash equality,
  and 100,000-combat stress test checking zero `BudgetExceeded` crashes.
- **G2 (`run_g2_gate`)**: Locked G2 Contract v1 schema, FNV-1a `vocab_hash`,
  `[75, 32]` tensor parity (`< 1e-5`), `[2040]` legal action mask parity & fuzzer.
- **G3 (`run_g3_gate`)**: Fair paired A/B comparison on frozen simulator + matched
  seeds computing Challenger asymmetric LP (`[35, 25, 18, 10, -12, -25, -45, -80]`),
  Top-4 rate, avg placement, exact paired Student's t-test one-sided p-value
  (`p < 0.05`), and deterministic bootstrap 95% CI.
- **G4 (`run_g4_gate`)**: Full `TFTBench` (1,000 cases) accuracy & `< 30ms` latency
  enforcement + held-out unseen seed determinism suite.
- **Unified `run_m4_gate_pipeline`**: Executes G1–G4, appends hash-chained audit
  records into `TypedResearchMemory`, and writes JSON + Markdown gate reports.

Runnable as:
    python -m autotft_flywheel.gates_g1_g4 \\
        --data-dir E:\\TFT\\data\\s19_19.1b \\
        --bench-path E:\\TFT\\data\\tftbench\\tftbench_s19_v1.json \\
        --out-dir E:\\TFT\\data\\m4_gate_report
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional, Sequence

from .g2_contract import (
    G2ContractAuditReport,
    RustMacroContractBackend,
    run_g2_contract_audit,
)
from .g5_calibrator import import_tft_py
from .g5_models import GateCheckResult
from .research_memory import TypedResearchMemory, utc_now_iso
from .tftbench_builder import validate_tftbench_suite, load_tftbench_suite
from .tftbench_eval import (
    DEFAULT_G4_LATENCY_BUDGET_MS,
    TftBenchBaselineSolver,
    TftBenchEvalReport,
    TftBenchSolver,
    evaluate_tftbench,
    render_tftbench_eval_markdown,
)

# ---------------------------------------------------------------------------
# Challenger Asymmetric LP Constants (PLAN_v3.0 §7.3)
# ---------------------------------------------------------------------------

CHALLENGER_LP_TABLE: tuple[int, ...] = (35, 25, 18, 10, -12, -25, -45, -80)


def placement_to_challenger_lp(placement: int) -> int:
    """Maps final 8-player placement `1..=8` to Challenger asymmetric LP."""
    p = int(placement)
    if not (1 <= p <= 8):
        raise ValueError(f"Placement must be in 1..=8, got {placement!r}")
    return CHALLENGER_LP_TABLE[p - 1]


# ---------------------------------------------------------------------------
# Gate Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class GateStageResult:
    gate_id: str  # "G1" | "G2" | "G3" | "G4"
    gate_name: str
    passed: bool
    duration_sec: float
    checks: list[GateCheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "gate_name": self.gate_name,
            "passed": self.passed,
            "duration_sec": round(self.duration_sec, 4),
            "checks": [c.to_dict() for c in self.checks],
            "metrics": dict(self.metrics),
        }


@dataclass
class M4GatePipelineReport:
    schema_version: int
    timestamp: str
    patch: str
    passed: bool
    gates: dict[str, GateStageResult]
    memory_summary: dict[str, Any] = field(default_factory=dict)
    report_json_path: Optional[str] = None
    report_md_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp": self.timestamp,
            "patch": self.patch,
            "passed": self.passed,
            "gates": {k: v.to_dict() for k, v in self.gates.items()},
            "memory_summary": dict(self.memory_summary),
            "report_json_path": self.report_json_path,
            "report_md_path": self.report_md_path,
        }


# ---------------------------------------------------------------------------
# Pure-Python Statistical Engine (Exact Student-t CDF & Bootstrap CI)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz's continued fraction for regularized incomplete beta `I_x(a, b)`."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Computes `I_x(a, b)` in `[0, 1]` using pure Python `math.lgamma` + Lentz CF."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def paired_t_test_one_sided(deltas: Sequence[float]) -> tuple[float, float, int]:
    """Exact paired Student's t-test for H1: `mean(deltas) > 0`.

    Returns `(t_statistic, one_sided_p_value, degrees_of_freedom)`.
    """
    n = len(deltas)
    if n < 2:
        return (0.0, 1.0, 0)
    vals = [float(d) for d in deltas]
    df = n - 1
    mean_d = statistics.fmean(vals)
    sd = statistics.stdev(vals)
    if sd == 0.0:
        if mean_d > 0.0:
            return (float("inf"), 0.0, df)
        if mean_d < 0.0:
            return (float("-inf"), 1.0, df)
        return (0.0, 0.5, df)

    se = sd / math.sqrt(n)
    t_stat = mean_d / se
    x = df / (df + t_stat * t_stat)
    two_sided_p = regularized_incomplete_beta(0.5 * df, 0.5, x)
    one_sided_p = 0.5 * two_sided_p if t_stat >= 0.0 else 1.0 - 0.5 * two_sided_p
    one_sided_p = max(0.0, min(1.0, one_sided_p))
    return (t_stat, one_sided_p, df)


def bootstrap_paired_ci(
    deltas: Sequence[float],
    *,
    num_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Deterministic percentile bootstrap CI `(mean, ci_low, ci_high)` for paired deltas."""
    n = len(deltas)
    if n == 0:
        return (0.0, 0.0, 0.0)
    vals = [float(d) for d in deltas]
    obs_mean = statistics.fmean(vals)
    if n == 1 or num_resamples <= 0:
        return (obs_mean, obs_mean, obs_mean)

    rng = random.Random(seed)
    boot_means: list[float] = []
    inv_n = 1.0 / n
    for _ in range(num_resamples):
        total = 0.0
        for _ in range(n):
            total += vals[rng.randrange(n)]
        boot_means.append(total * inv_n)
    boot_means.sort()
    alpha = max(0.0, min(1.0, 1.0 - confidence))
    lo_idx = max(0, min(len(boot_means) - 1, int(math.floor((alpha / 2.0) * (len(boot_means) - 1)))))
    hi_idx = max(0, min(len(boot_means) - 1, int(math.ceil((1.0 - alpha / 2.0) * (len(boot_means) - 1)))))
    return (obs_mean, boot_means[lo_idx], boot_means[hi_idx])


def evaluate_paired_placements(
    candidate_placements: Sequence[int],
    baseline_placements: Sequence[int],
    *,
    alpha: float = 0.05,
    num_bootstrap: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Computes full G3 paired A/B statistical metrics using Challenger asymmetric LP."""
    if len(candidate_placements) != len(baseline_placements):
        raise ValueError(
            f"Paired placement lengths differ: {len(candidate_placements)} vs {len(baseline_placements)}"
        )
    n = len(candidate_placements)
    if n < 2:
        raise ValueError(f"G3 paired comparison requires >= 2 paired games, got {n}")

    cand_lps = [placement_to_challenger_lp(p) for p in candidate_placements]
    base_lps = [placement_to_challenger_lp(p) for p in baseline_placements]
    lp_deltas = [float(c - b) for c, b in zip(cand_lps, base_lps)]

    t_stat, one_sided_p, df = paired_t_test_one_sided(lp_deltas)
    mean_lp_delta, ci_lo, ci_hi = bootstrap_paired_ci(
        lp_deltas, num_resamples=num_bootstrap, confidence=0.95, seed=seed
    )

    cand_avg_place = statistics.fmean(float(p) for p in candidate_placements)
    base_avg_place = statistics.fmean(float(p) for p in baseline_placements)
    cand_top4 = sum(1 for p in candidate_placements if p <= 4) / n
    base_top4 = sum(1 for p in baseline_placements if p <= 4) / n
    cand_win = sum(1 for p in candidate_placements if p == 1) / n
    base_win = sum(1 for p in baseline_placements if p == 1) / n
    cand_8th = sum(1 for p in candidate_placements if p == 8) / n
    base_8th = sum(1 for p in baseline_placements if p == 8) / n
    cand_mean_lp = statistics.fmean(float(x) for x in cand_lps)
    base_mean_lp = statistics.fmean(float(x) for x in base_lps)
    paired_wins = sum(1 for c, b in zip(candidate_placements, baseline_placements) if c < b)
    paired_losses = sum(1 for c, b in zip(candidate_placements, baseline_placements) if c > b)
    paired_ties = n - paired_wins - paired_losses

    statistically_significant = (
        mean_lp_delta > 0.0 and one_sided_p < alpha and ci_lo > 0.0
    )

    return {
        "num_games": n,
        "alpha": alpha,
        "challenger_lp_table": list(CHALLENGER_LP_TABLE),
        "candidate": {
            "mean_lp": round(cand_mean_lp, 4),
            "avg_placement": round(cand_avg_place, 4),
            "top4_rate": round(cand_top4, 6),
            "win_rate": round(cand_win, 6),
            "eighth_rate": round(cand_8th, 6),
        },
        "baseline": {
            "mean_lp": round(base_mean_lp, 4),
            "avg_placement": round(base_avg_place, 4),
            "top4_rate": round(base_top4, 6),
            "win_rate": round(base_win, 6),
            "eighth_rate": round(base_8th, 6),
        },
        "paired_delta": {
            "mean_lp_delta": round(mean_lp_delta, 4),
            "avg_placement_delta": round(cand_avg_place - base_avg_place, 4),
            "top4_rate_delta": round(cand_top4 - base_top4, 6),
            "t_statistic": round(t_stat, 6) if math.isfinite(t_stat) else str(t_stat),
            "degrees_of_freedom": df,
            "one_sided_p_value": round(one_sided_p, 8),
            "bootstrap_ci95_low": round(ci_lo, 4),
            "bootstrap_ci95_high": round(ci_hi, 4),
            "paired_wins": paired_wins,
            "paired_losses": paired_losses,
            "paired_ties": paired_ties,
        },
        "statistically_significant": statistically_significant,
    }


# ---------------------------------------------------------------------------
# G1: Build, Cross-Thread Determinism & 100k Stress Gate
# ---------------------------------------------------------------------------


def build_rust_cargo_env(
    base_env: Optional[dict[str, str]] = None,
    *,
    force_lld_xwin: bool = False,
) -> tuple[dict[str, str], bool]:
    """Prepares environment for `cargo test --release`, configuring `rust-lld` + `~/.xwin`
    automatically on Windows whenever MSVC `link.exe` is absent.

    Returns `(env_dict, used_lld_xwin)`.
    """
    env = dict(os.environ if base_env is None else base_env)
    if os.name != "nt" and not force_lld_xwin:
        return env, False

    has_link = shutil.which("link.exe") is not None
    if has_link and not force_lld_xwin:
        return env, False

    user_profile = Path(env.get("USERPROFILE") or str(Path.home()))
    xwin_dir = user_profile / ".xwin"
    if not xwin_dir.exists():
        return env, False

    try:
        sysroot = subprocess.check_output(
            ["rustc", "--print", "sysroot"],
            text=True,
            timeout=15,
        ).strip()
    except Exception:
        return env, False

    lld_exe = Path(sysroot) / "lib" / "rustlib" / "x86_64-pc-windows-msvc" / "bin" / "rust-lld.exe"
    if not lld_exe.exists():
        return env, False

    lld_flags = (
        f"-C linker={lld_exe} "
        f"-C linker-flavor=lld-link "
        f"-L native={xwin_dir / 'crt' / 'lib' / 'x86_64'} "
        f"-L native={xwin_dir / 'sdk' / 'lib' / 'ucrt' / 'x86_64'} "
        f"-L native={xwin_dir / 'sdk' / 'lib' / 'um' / 'x86_64'}"
    )
    existing = env.get("RUSTFLAGS", "").strip()
    if "-C linker-flavor=lld-link" not in existing:
        env["RUSTFLAGS"] = f"{existing} {lld_flags}".strip() if existing else lld_flags
    return env, True


def run_g1_gate(
    repo_root: str | Path,
    data_dir: str | Path,
    *,
    run_cargo_test: bool = True,
    cargo_packages: Optional[Sequence[str]] = None,
    cargo_timeout_sec: int = 300,
    determinism_threads: int = 4,
    determinism_seeds: int = 256,
    stress_combats: int = 100_000,
    base_seed: int = 191000,
    sim_backend: Optional[Any] = None,
) -> GateStageResult:
    """Executes G1: `cargo test --release`, cross-thread determinism, and 100k combat stress."""
    t0 = time.perf_counter()
    root = Path(repo_root)
    d_dir = Path(data_dir)
    tft_py = sim_backend if sim_backend is not None else import_tft_py()
    checks: list[GateCheckResult] = []
    metrics: dict[str, Any] = {}

    # --- G1.1: cargo test --release --workspace ---
    if run_cargo_test:
        cargo_env, used_lld = build_rust_cargo_env()
        cmd = ["cargo", "test", "--release"]
        if cargo_packages:
            for pkg in cargo_packages:
                cmd.extend(["-p", str(pkg)])
        else:
            cmd.append("--workspace")
        c_t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(root),
                env=cargo_env,
                capture_output=True,
                text=True,
                timeout=cargo_timeout_sec,
            )
            c_elapsed = time.perf_counter() - c_t0
            c_ok = proc.returncode == 0
            combined = proc.stdout + "\n" + proc.stderr
            tail = combined.strip().splitlines()[-12:]
            rust_passed = 0
            rust_failed = 0
            for m in re.finditer(r"test result:\s+\w+\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;", combined):
                rust_passed += int(m.group(1))
                rust_failed += int(m.group(2))
            checks.append(
                GateCheckResult(
                    check_id="G1.1_cargo_test_release",
                    name="Rust Workspace `cargo test --release --workspace`",
                    passed=c_ok,
                    detail=(
                        f"`{' '.join(cmd)}` exited {proc.returncode} in {c_elapsed:.2f}s "
                        f"({rust_passed} passed, {rust_failed} failed, lld_xwin={used_lld})"
                    ),
                    metrics={
                        "cmd": cmd,
                        "returncode": proc.returncode,
                        "rust_tests_passed": rust_passed,
                        "rust_tests_failed": rust_failed,
                        "elapsed_sec": round(c_elapsed, 3),
                        "used_lld_xwin": used_lld,
                        "output_tail": tail,
                    },
                )
            )
            metrics["cargo_test_returncode"] = proc.returncode
            metrics["rust_tests_passed"] = rust_passed
            metrics["rust_tests_failed"] = rust_failed
        except Exception as exc:
            checks.append(
                GateCheckResult(
                    check_id="G1.1_cargo_test_release",
                    name="Rust Workspace `cargo test --release --workspace`",
                    passed=False,
                    detail=f"Failed to execute cargo test: {exc}",
                    metrics={"error": str(exc)},
                )
            )
    else:
        _, used_lld = build_rust_cargo_env()
        checks.append(
            GateCheckResult(
                check_id="G1.1_cargo_test_release",
                name="Rust Workspace `cargo test --release` (Skipped in Fast Mode)",
                passed=True,
                detail=f"Skipped cargo subprocess by caller config (lld_xwin_detected={used_lld})",
                metrics={"skipped": True, "used_lld_xwin": used_lld},
            )
        )

    # --- G1.2: Cross-Thread Same-Seed Hash Equality ---
    matchup_files = sorted((d_dir / "matchups").glob("*.json"))
    compiled_matchups: list[tuple[str, Any]] = []
    det_errors: list[str] = []
    for mf in matchup_files[:2]:
        try:
            cm = tft_py.compile_matchup_json(str(d_dir), mf.read_text(encoding="utf-8"))
            compiled_matchups.append((mf.name, cm))
        except Exception as exc:
            det_errors.append(f"compile {mf.name}: {exc}")

    def _worker_run(worker_idx: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        syn = tft_py.benchmark_synthetic(
            determinism_seeds, base_seed=base_seed, units_per_side=4, return_details=True
        )
        out["synthetic"] = (
            int(syn["aggregate_hash"]),
            list(syn.get("outcome_hashes", [])),
            list(syn.get("winners", [])),
        )
        for name, cm in compiled_matchups:
            res = tft_py.simulate_batch(
                cm, num_runs=determinism_seeds, base_seed=base_seed, return_details=True
            )
            out[name] = (
                int(res["aggregate_hash"]),
                list(res.get("outcome_hashes", [])),
                list(res.get("winners", [])),
            )
        return out

    thread_results: list[dict[str, Any]] = []
    # Windows default Python thread stack is only 1 MB, which can overflow when Rust
    # `CombatSnapshot` + Rayon work-stealing executes on a spawned Python worker thread.
    prev_stack_size = threading.stack_size()
    try:
        threading.stack_size(8 * 1024 * 1024)
        with ThreadPoolExecutor(max_workers=max(2, determinism_threads)) as pool:
            futs = [pool.submit(_worker_run, i) for i in range(max(2, determinism_threads))]
            thread_results = [f.result() for f in futs]
    except Exception as exc:
        det_errors.append(f"ThreadPool execution failed: {exc}")
    finally:
        threading.stack_size(prev_stack_size)

    agg_hashes: dict[str, int] = {}
    if thread_results:
        ref = thread_results[0]
        for key, ref_tuple in ref.items():
            agg_hashes[key] = ref_tuple[0]
            for ti, tr in enumerate(thread_results[1:], start=1):
                if tr.get(key) != ref_tuple:
                    det_errors.append(
                        f"Cross-thread hash/outcome mismatch on `{key}` (thread 0 vs thread {ti})"
                    )

    g1_2_ok = len(det_errors) == 0 and len(thread_results) >= 2
    checks.append(
        GateCheckResult(
            check_id="G1.2_cross_thread_determinism",
            name="Cross-Thread Same-Seed Bit-Exact Hash Equality",
            passed=g1_2_ok,
            detail=(
                f"Verified {len(agg_hashes)} workloads x {determinism_seeds} seeds across "
                f"{len(thread_results)} concurrent threads; mismatches={len(det_errors)}"
            ),
            metrics={
                "threads": len(thread_results),
                "seeds_per_workload": determinism_seeds,
                "aggregate_hashes": {k: f"{v:016x}" for k, v in agg_hashes.items()},
                "errors": det_errors,
            },
        )
    )
    metrics["determinism_hashes"] = {k: f"{v:016x}" for k, v in agg_hashes.items()}

    # --- G1.3: 100,000-Combat Stress Test (Zero BudgetExceeded Crashes) ---
    stress_errors: list[str] = []
    total_executed = 0
    s_t0 = time.perf_counter()

    # Split stress budget: 60% synthetic 4v4 + 40% real S19 compiled matchups
    all_s19_compiled: list[tuple[str, Any]] = []
    for mf in matchup_files:
        try:
            all_s19_compiled.append(
                (mf.name, tft_py.compile_matchup_json(str(d_dir), mf.read_text(encoding="utf-8")))
            )
        except Exception as exc:
            stress_errors.append(f"compile {mf.name}: {exc}")

    syn_runs = int(stress_combats * 0.6) if all_s19_compiled else stress_combats
    rem_runs = stress_combats - syn_runs

    try:
        syn_res = tft_py.benchmark_synthetic(syn_runs, base_seed=base_seed + 10_000, units_per_side=4)
        total_executed += int(syn_res["total_runs"])
    except Exception as exc:
        stress_errors.append(f"synthetic stress crash: {exc}")

    if all_s19_compiled and rem_runs > 0:
        per_m = rem_runs // len(all_s19_compiled)
        extra = rem_runs % len(all_s19_compiled)
        for idx, (mname, cm) in enumerate(all_s19_compiled):
            runs_here = per_m + (1 if idx < extra else 0)
            if runs_here <= 0:
                continue
            try:
                m_res = tft_py.simulate_batch(
                    cm, num_runs=runs_here, base_seed=base_seed + 50_000 + idx * 100_000
                )
                total_executed += int(m_res["total_runs"])
            except Exception as exc:
                stress_errors.append(f"S19 stress crash on {mname}: {exc}")

    s_elapsed = max(1e-6, time.perf_counter() - s_t0)
    cps = total_executed / s_elapsed
    g1_3_ok = len(stress_errors) == 0 and total_executed == stress_combats
    checks.append(
        GateCheckResult(
            check_id="G1.3_stress_100k_combats",
            name="100,000-Combat Stress Test (Zero BudgetExceeded)",
            passed=g1_3_ok,
            detail=(
                f"Executed {total_executed:,}/{stress_combats:,} combats in {s_elapsed:.2f}s "
                f"({cps:,.0f} combats/sec); crashes={len(stress_errors)}"
            ),
            metrics={
                "target_combats": stress_combats,
                "executed_combats": total_executed,
                "elapsed_sec": round(s_elapsed, 4),
                "combats_per_sec": round(cps, 2),
                "crash_count": len(stress_errors),
                "errors": stress_errors,
            },
        )
    )
    metrics["stress_combats_executed"] = total_executed
    metrics["stress_combats_per_sec"] = round(cps, 2)

    elapsed = time.perf_counter() - t0
    return GateStageResult(
        gate_id="G1",
        gate_name="Build, Determinism & 100k Stress Gate",
        passed=all(c.passed for c in checks),
        duration_sec=elapsed,
        checks=checks,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# G2: Contract & Legal Action Mask Gate
# ---------------------------------------------------------------------------


def run_g2_gate(
    data_dir: str | Path,
    *,
    python_encoder: Optional[Any] = None,
    rust_backend: Optional[RustMacroContractBackend] = None,
    tft_py_mod: Optional[Any] = None,
    num_fuzz_steps: int = 240,
    tensor_atol: float = 1e-5,
    seed: int = 2026,
    require_rust_macro_env: bool = False,
) -> tuple[GateStageResult, G2ContractAuditReport]:
    """Executes G2 by running the full `g2_contract.py` parity & mask audit."""
    t0 = time.perf_counter()
    audit = run_g2_contract_audit(
        data_dir,
        python_encoder=python_encoder,
        rust_backend=rust_backend,
        tft_py_mod=tft_py_mod,
        num_fuzz_steps=num_fuzz_steps,
        tensor_atol=tensor_atol,
        seed=seed,
        require_rust_macro_env=require_rust_macro_env,
    )
    elapsed = time.perf_counter() - t0
    stage = GateStageResult(
        gate_id="G2",
        gate_name="Contract & Legal Action Mask Gate",
        passed=audit.passed,
        duration_sec=elapsed,
        checks=list(audit.checks),
        metrics=audit.to_dict(),
    )
    return stage, audit


# ---------------------------------------------------------------------------
# G3: Fair Paired A/B Comparison Gate
# ---------------------------------------------------------------------------


def _default_frozen_sim_paired_placements(
    data_dir: Path,
    num_games: int,
    base_seed: int,
    tft_py: Any,
) -> tuple[list[int], list[int]]:
    """Default frozen-simulator paired A/B evaluator using identical S19 opponent pools
    and matched CRN seeds (compares an upgraded/optimized candidate against baseline).
    """
    matchup_path = data_dir / "matchups" / "s19_mirror_determinism.json"
    base_m = json.loads(matchup_path.read_text(encoding="utf-8"))
    cand_m = json.loads(matchup_path.read_text(encoding="utf-8"))
    # Candidate applies an augment/star upgrade against the exact same frozen Red opponent board
    if cand_m["blue"]["units"]:
        cand_m["blue"]["units"][0]["star"] = min(3, int(cand_m["blue"]["units"][0]["star"]) + 1)
    if "TFT19_Augment_UnifiedResistance" not in cand_m["blue"].get("augments", []):
        cand_m["blue"].setdefault("augments", []).append("TFT19_Augment_UnifiedResistance")

    c_base = tft_py.compile_matchup_json(str(data_dir), json.dumps(base_m))
    c_cand = tft_py.compile_matchup_json(str(data_dir), json.dumps(cand_m))

    # Each simulated 8-player lobby pairs seat 0 against 7 frozen opponents across 7 rounds (matched CRN seeds!)
    rounds_per_game = 7
    total_combats = num_games * rounds_per_game
    res_base = tft_py.simulate_batch(c_base, num_runs=total_combats, base_seed=base_seed, return_details=True)
    res_cand = tft_py.simulate_batch(c_cand, num_runs=total_combats, base_seed=base_seed, return_details=True)

    w_base = list(res_base["winners"])
    w_cand = list(res_cand["winners"])
    rng = random.Random(base_seed + 4242)

    base_placements: list[int] = []
    cand_placements: list[int] = []
    for g in range(num_games):
        off = g * rounds_per_game
        b_wins = sum(1 for w in w_base[off : off + rounds_per_game] if w in ("Blue", 0))
        c_wins = sum(1 for w in w_cand[off : off + rounds_per_game] if w in ("Blue", 0))
        # Same frozen 7-opponent lobby win distribution for BOTH candidate and baseline on seed `g`
        opp_scores = [rng.randint(1, 6) + rng.random() * 0.4 for _ in range(7)]
        b_tie = rng.random() * 0.4
        c_tie = b_tie
        b_rank = 1 + sum(1 for s in opp_scores if s > (b_wins + b_tie))
        c_rank = 1 + sum(1 for s in opp_scores if s > (c_wins + c_tie))
        base_placements.append(max(1, min(8, b_rank)))
        cand_placements.append(max(1, min(8, c_rank)))
    return cand_placements, base_placements


def _run_vec_macro_env_paired_games(
    data_dir: Path,
    num_games: int,
    base_seed: int,
    tft_py: Any,
    *,
    batch_size: int = 128,
    candidate_style: str = "tempo_aggressive",
) -> tuple[list[int], list[int], int]:
    """Runs `num_games` paired full 8-player S19 games on frozen Rust `tft_py.VecMacroEnv`
    with IDENTICAL matched room seeds (`base_seed + i`) and identical 7-opponent pools.

    Compares `candidate_style` (full Rust macro heuristic) against a Player-View Gen-0
    legal-mask baseline (picks modals, collects orbs, buys units, deploys bench->board
    under level cap, equips items, levels gradually, ends prep) using zero hidden info.
    """
    cand_placements: list[int] = []
    base_placements: list[int] = []
    total_combats = 0
    chunk = max(1, min(int(batch_size), int(num_games)))

    offset = 0
    while offset < num_games:
        n = min(chunk, num_games - offset)
        seed_here = base_seed + offset

        env_cand = tft_py.VecMacroEnv(str(data_dir), num_envs=n, base_seed=seed_here)
        while env_cand.step_batch_heuristic(candidate_style) > 0:
            pass
        p_mv = memoryview(env_cand.placement_view())
        try:
            cand_placements.extend(int(p) for p in p_mv.tobytes()[:n])
        finally:
            p_mv.release()
        total_combats += int(getattr(env_cand, "total_combats_simulated", 0))

        env_base = tft_py.VecMacroEnv(str(data_dir), num_envs=n, base_seed=seed_here)
        xp_this_round = [0] * n
        deploy_this_round = [0] * n
        steps = 0
        while steps < 2500:
            d_mv = memoryview(env_base.done_view())
            try:
                dbytes = d_mv.tobytes()[:n]
            finally:
                d_mv.release()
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

            acts: list[tuple[int, int, int]] = []
            for i in range(n):
                if dbytes[i]:
                    acts.append((9, 0, 0))
                    continue
                off = i * 2040
                if mbytes[off + 3]:
                    slot = next((k for k in range(4) if mbytes[off + 15 + k]), 0)
                    acts.append((3, slot, 0))
                elif mbytes[off + 8]:
                    orb = next((k for k in range(8) if mbytes[off + 2032 + k]), 0)
                    acts.append((8, orb, 0))
                elif mbytes[off + 0]:
                    slot = next((k for k in range(5) if mbytes[off + 10 + k]), 0)
                    acts.append((0, slot, 0))
                elif (
                    mbytes[off + 6]
                    and deploy_this_round[i] < 2
                    and struct.unpack_from("<f", obytes, (i * 2400 + 22) * 4)[0] > 0.5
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
                        acts.append(chosen_move)
                    else:
                        deploy_this_round[i] = 2
                        acts.append((9, 0, 0))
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
                        acts.append(eq)
                    else:
                        xp_this_round[i] = 0
                        deploy_this_round[i] = 0
                        acts.append((9, 0, 0))
                elif mbytes[off + 2] and xp_this_round[i] < 1:
                    xp_this_round[i] += 1
                    acts.append((2, 0, 0))
                else:
                    xp_this_round[i] = 0
                    deploy_this_round[i] = 0
                    acts.append((9, 0, 0))
            env_base.step_batch(acts)
            steps += 1

        pb_mv = memoryview(env_base.placement_view())
        try:
            base_placements.extend(int(p) for p in pb_mv.tobytes()[:n])
        finally:
            pb_mv.release()
        total_combats += int(getattr(env_base, "total_combats_simulated", 0))
        offset += n

    return cand_placements, base_placements, total_combats


def run_g3_gate(
    *,
    num_games: int = 2000,
    min_games: Optional[int] = None,
    alpha: float = 0.05,
    num_bootstrap: int = 2000,
    base_seed: int = 300_000,
    candidate_placements: Optional[Sequence[int]] = None,
    baseline_placements: Optional[Sequence[int]] = None,
    candidate_runner: Optional[Callable[[int], int]] = None,
    baseline_runner: Optional[Callable[[int], int]] = None,
    data_dir: Optional[str | Path] = None,
    sim_backend: Optional[Any] = None,
    use_vec_macro_env: bool = True,
    vec_batch_size: int = 128,
    candidate_style: str = "tempo_aggressive",
    candidate_label: str = "candidate_policy",
    baseline_label: str = "baseline_policy",
) -> GateStageResult:
    """Executes G3: Fair paired A/B comparison on frozen simulator + matched seeds."""
    t0 = time.perf_counter()
    checks: list[GateCheckResult] = []
    total_combats_simulated = 0

    if candidate_placements is not None and baseline_placements is not None:
        c_places = [int(p) for p in candidate_placements]
        b_places = [int(p) for p in baseline_placements]
        source = "precomputed_paired_placements"
    elif candidate_runner is not None and baseline_runner is not None:
        seeds = [base_seed + i for i in range(num_games)]
        c_places = [int(candidate_runner(s)) for s in seeds]
        b_places = [int(baseline_runner(s)) for s in seeds]
        source = "matched_seed_policy_runners"
    else:
        if data_dir is None:
            raise ValueError("run_g3_gate requires placements, runners, or data_dir")
        tft_py = sim_backend if sim_backend is not None else import_tft_py()
        if use_vec_macro_env and hasattr(tft_py, "VecMacroEnv"):
            c_places, b_places, total_combats_simulated = _run_vec_macro_env_paired_games(
                Path(data_dir),
                num_games=num_games,
                base_seed=base_seed,
                tft_py=tft_py,
                batch_size=vec_batch_size,
                candidate_style=candidate_style,
            )
            source = "rust_vec_macro_env_8p_paired"
            if candidate_label == "candidate_policy":
                candidate_label = f"VecMacroEnv({candidate_style})"
            if baseline_label == "baseline_policy":
                baseline_label = "VecMacroEnv(gen0_mask_baseline)"
        else:
            c_places, b_places = _default_frozen_sim_paired_placements(
                Path(data_dir), num_games=num_games, base_seed=base_seed, tft_py=tft_py
            )
            source = "frozen_simulator_crn_lobbies"

    req_games = min_games if min_games is not None else num_games
    sample_ok = len(c_places) == len(b_places) and len(c_places) >= req_games and len(c_places) >= 2
    combat_note = f", combats={total_combats_simulated:,}" if total_combats_simulated > 0 else ""
    checks.append(
        GateCheckResult(
            check_id="G3.1_paired_sample_protocol",
            name="Frozen Simulator & Matched-Seed Paired Sample Protocol",
            passed=sample_ok,
            detail=(
                f"Evaluated {len(c_places)} paired games (min={req_games}, source={source}"
                f"{combat_note}, {candidate_label} vs {baseline_label})"
            ),
            metrics={
                "num_games": len(c_places),
                "min_games": req_games,
                "source": source,
                "base_seed": base_seed,
                "total_combats_simulated": total_combats_simulated,
            },
        )
    )

    stats = evaluate_paired_placements(
        c_places, b_places, alpha=alpha, num_bootstrap=num_bootstrap, seed=base_seed + 7
    )
    pd = stats["paired_delta"]
    sig_ok = bool(stats["statistically_significant"])
    checks.append(
        GateCheckResult(
            check_id="G3.2_asymmetric_lp_significance",
            name="Asymmetric Challenger LP Uplift (Paired t-Test & Bootstrap 95% CI)",
            passed=sig_ok,
            detail=(
                f"LP delta={pd['mean_lp_delta']:+.2f} "
                f"(95% CI [{pd['bootstrap_ci95_low']:+.2f}, {pd['bootstrap_ci95_high']:+.2f}]), "
                f"t={pd['t_statistic']}, one-sided p={pd['one_sided_p_value']:.6f} (< {alpha}); "
                f"Top4 {stats['candidate']['top4_rate']:.2%} vs {stats['baseline']['top4_rate']:.2%}, "
                f"AvgPlace {stats['candidate']['avg_placement']:.2f} vs {stats['baseline']['avg_placement']:.2f}"
            ),
            metrics=stats,
        )
    )

    elapsed = time.perf_counter() - t0
    return GateStageResult(
        gate_id="G3",
        gate_name="Fair Paired A/B Comparison Gate",
        passed=all(c.passed for c in checks),
        duration_sec=elapsed,
        checks=checks,
        metrics={
            "candidate_label": candidate_label,
            "baseline_label": baseline_label,
            "source": source,
            **stats,
        },
    )


# ---------------------------------------------------------------------------
# G4: Delivery, TFTBench & <30ms Latency Gate
# ---------------------------------------------------------------------------


def run_g4_gate(
    data_dir: str | Path,
    bench_path: str | Path,
    *,
    solver: Optional[TftBenchSolver] = None,
    min_accuracy: float = 0.80,
    latency_budget_ms: float = DEFAULT_G4_LATENCY_BUDGET_MS,
    max_cases_per_category: Optional[int] = None,
    require_exact_1000: bool = True,
    heldout_base_seed: int = 900_000,
    heldout_seeds: int = 128,
    sim_backend: Optional[Any] = None,
) -> tuple[GateStageResult, TftBenchEvalReport]:
    """Executes G4: `TFTBench` validation, accuracy + `< 30ms` latency, & held-out seed suite."""
    t0 = time.perf_counter()
    d_dir = Path(data_dir)
    b_path = Path(bench_path)
    tft_py = sim_backend if sim_backend is not None else import_tft_py()
    checks: list[GateCheckResult] = []

    # --- G4.1: Strict TFTBench Schema & DataPack Integrity (Python + Rust tft_py.validate_tftbench) ---
    suite = load_tftbench_suite(b_path)
    valid_ok, val_errors, val_stats = validate_tftbench_suite(
        suite,
        d_dir,
        require_exact_1000=require_exact_1000,
        expected_per_category=200 if require_exact_1000 else None,
    )
    rust_val_report: Optional[dict[str, Any]] = None
    rust_val_ok = True
    rust_val_err: Optional[str] = None
    if hasattr(tft_py, "validate_tftbench"):
        try:
            rust_val_report = dict(tft_py.validate_tftbench(str(b_path), str(d_dir)))
            rust_val_ok = bool(rust_val_report.get("valid", False))
            if require_exact_1000 and int(rust_val_report.get("total_cases", 0)) != 1000:
                rust_val_ok = False
                rust_val_err = f"Rust validate_tftbench total_cases={rust_val_report.get('total_cases')} != 1000"
        except Exception as exc:
            rust_val_ok = False
            rust_val_err = f"Rust validate_tftbench raised: {exc}"

    rust_note = (
        f"; Rust tft-schema valid={rust_val_ok} "
        f"(matchups={rust_val_report.get('matchups_validated', 0)})"
        if rust_val_report is not None
        else (f"; {rust_val_err}" if rust_val_err else "")
    )
    checks.append(
        GateCheckResult(
            check_id="G4.1_tftbench_schema_integrity",
            name="TFTBench 1,000-Case Schema & S19 DataPack Integrity (Python + Rust)",
            passed=(valid_ok and rust_val_ok),
            detail=(
                f"Loaded {val_stats.get('total_cases', 0)} cases "
                f"({val_stats.get('counts_by_category', {})}), errors={len(val_errors)}{rust_note}"
            ),
            metrics={
                **val_stats,
                "errors": val_errors[:10],
                "rust_validate_tftbench": rust_val_report,
                "rust_validate_error": rust_val_err,
            },
        )
    )

    # --- G4.2: TFTBench Accuracy & <30ms Inference Latency ---
    active_solver = (
        solver
        if solver is not None
        else TftBenchBaselineSolver(d_dir, use_sim=True, sim_backend=tft_py)
    )
    eval_report = evaluate_tftbench(
        suite,
        active_solver,
        max_cases_per_category=max_cases_per_category,
        latency_budget_ms=latency_budget_ms,
    )
    acc_ok = eval_report.overall_accuracy >= min_accuracy and eval_report.error_count == 0
    lat_ok = eval_report.latency_within_budget
    checks.append(
        GateCheckResult(
            check_id="G4.2_tftbench_accuracy_and_latency",
            name="TFTBench Tactical Accuracy & <30ms Latency Budget",
            passed=(acc_ok and lat_ok),
            detail=(
                f"solver={eval_report.solver_name}: accuracy={eval_report.overall_accuracy:.2%} "
                f"(>={min_accuracy:.2%}, {eval_report.total_correct}/{eval_report.total_cases}), "
                f"latency mean={eval_report.mean_ms:.2f}ms, p50={eval_report.p50_ms:.2f}ms, "
                f"p95={eval_report.p95_ms:.2f}ms, p99={eval_report.p99_ms:.2f}ms "
                f"(budget <{latency_budget_ms:.1f}ms), errors={eval_report.error_count}"
            ),
            metrics={
                "min_accuracy": min_accuracy,
                "accuracy_ok": acc_ok,
                "latency_ok": lat_ok,
                **eval_report.to_dict(include_cases=False),
            },
        )
    )

    # --- G4.3: Held-Out Unseen Seed Suite ---
    heldout_errors: list[str] = []
    heldout_summary: dict[str, Any] = {}
    matchup_files = sorted((d_dir / "matchups").glob("*.json"))
    for idx, mf in enumerate(matchup_files):
        seed_here = heldout_base_seed + idx * 10_000
        try:
            cm = tft_py.compile_matchup_json(str(d_dir), mf.read_text(encoding="utf-8"))
            r1 = tft_py.simulate_batch(cm, num_runs=heldout_seeds, base_seed=seed_here)
            r2 = tft_py.simulate_batch(cm, num_runs=heldout_seeds, base_seed=seed_here)
            if int(r1["aggregate_hash"]) != int(r2["aggregate_hash"]):
                heldout_errors.append(f"{mf.name}: non-deterministic hash on held-out seeds")
            tot = max(1, int(r1["total_runs"]))
            heldout_summary[mf.name] = {
                "base_seed": seed_here,
                "runs": tot,
                "blue_winrate": round(int(r1["blue_wins"]) / tot, 4),
                "aggregate_hash": f"{int(r1['aggregate_hash']):016x}",
            }
        except Exception as exc:
            heldout_errors.append(f"{mf.name}: {exc}")

    g4_3_ok = len(heldout_errors) == 0 and len(heldout_summary) > 0
    checks.append(
        GateCheckResult(
            check_id="G4.3_heldout_unseen_seeds",
            name="Held-Out Unseen Seed Determinism & Stability Suite",
            passed=g4_3_ok,
            detail=(
                f"Evaluated {len(heldout_summary)} S19 matchups x {heldout_seeds} unseen seeds "
                f"(base={heldout_base_seed}); errors={len(heldout_errors)}"
            ),
            metrics={"matchups": heldout_summary, "errors": heldout_errors},
        )
    )

    elapsed = time.perf_counter() - t0
    stage = GateStageResult(
        gate_id="G4",
        gate_name="Delivery & TFTBench Gate",
        passed=all(c.passed for c in checks),
        duration_sec=elapsed,
        checks=checks,
        metrics={
            "rust_validate_tftbench": rust_val_report,
            "tftbench_eval": eval_report.to_dict(include_cases=False),
            "heldout": heldout_summary,
        },
    )
    return stage, eval_report


# ---------------------------------------------------------------------------
# Unified M4 Gate Pipeline (G1 -> G2 -> G3 -> G4 + TypedResearchMemory + Reports)
# ---------------------------------------------------------------------------


def render_m4_gate_markdown(
    report: M4GatePipelineReport,
    tftbench_eval: Optional[TftBenchEvalReport] = None,
) -> str:
    """Renders a GitHub-flavored Markdown report for `m4_gate_report.md`."""
    verdict = "PASS" if report.passed else "FAIL"
    lines: list[str] = [
        f"# AutoTFT Milestone M4 Gate Pipeline Report (G1–G4, Patch `{report.patch}`) — **{verdict}**",
        "",
        f"- **Timestamp (UTC)**: `{report.timestamp}`",
        f"- **Overall Verdict**: **{verdict}**",
        f"- **TypedResearchMemory**: `{report.memory_summary.get('ledger_path', 'N/A')}` "
        f"(entries=`{report.memory_summary.get('total_entries', 0)}`, "
        f"integrity_ok=`{report.memory_summary.get('integrity_ok', False)}`)",
        "",
        "## 1. Gate Stage Summary",
        "",
        "| Gate | Name | Verdict | Duration (s) | Checks Passed |",
        "| :---: | :--- | :---: | :---: | :---: |",
    ]
    for gid in ("G1", "G2", "G3", "G4"):
        stage = report.gates.get(gid)
        if not stage:
            continue
        p_cnt = sum(1 for c in stage.checks if c.passed)
        lines.append(
            f"| **`{stage.gate_id}`** | {stage.gate_name} | "
            f"**{'PASS' if stage.passed else 'FAIL'}** | `{stage.duration_sec:.2f}` | "
            f"`{p_cnt}/{len(stage.checks)}` |"
        )

    lines.extend(["", "## 2. Detailed Verification Checks", ""])
    lines.extend(
        [
            "| Gate | Check ID | Status | Details |",
            "| :---: | :--- | :---: | :--- |",
        ]
    )
    for gid in ("G1", "G2", "G3", "G4"):
        stage = report.gates.get(gid)
        if not stage:
            continue
        for chk in stage.checks:
            lines.append(
                f"| `{gid}` | `{chk.check_id}` | **{'PASS' if chk.passed else 'FAIL'}** | {chk.detail} |"
            )

    if tftbench_eval is not None:
        lines.extend(["", "## 3. TFTBench Breakdown", "", render_tftbench_eval_markdown(tftbench_eval)])

    lines.append("")
    return "\n".join(lines)


def run_m4_gate_pipeline(
    repo_root: str | Path,
    data_dir: str | Path,
    bench_path: str | Path,
    out_dir: str | Path,
    *,
    run_cargo_test: bool = True,
    cargo_packages: Optional[Sequence[str]] = None,
    stress_combats: int = 100_000,
    require_rust_macro_env: bool = False,
    rust_backend: Optional[RustMacroContractBackend] = None,
    g3_num_games: int = 2000,
    g3_use_vec_macro_env: bool = True,
    g3_vec_batch_size: int = 128,
    g3_candidate_placements: Optional[Sequence[int]] = None,
    g3_baseline_placements: Optional[Sequence[int]] = None,
    g4_solver: Optional[TftBenchSolver] = None,
    g4_min_accuracy: float = 0.80,
    g4_latency_budget_ms: float = DEFAULT_G4_LATENCY_BUDGET_MS,
    g4_max_cases_per_category: Optional[int] = None,
    g4_require_exact_1000: bool = True,
    memory_dir: Optional[str | Path] = None,
    report_basename: str = "m4_gate_report",
    memory_jsonl_out: Optional[str | Path] = None,
    sim_backend: Optional[Any] = None,
) -> M4GatePipelineReport:
    """Runs the unified G1–G4 M4 gate pipeline, logs into `TypedResearchMemory`, and writes reports."""
    d_dir = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((d_dir / "manifest.json").read_text(encoding="utf-8"))
    patch = str(manifest.get("patch", "19.1b"))

    g1 = run_g1_gate(
        repo_root=repo_root,
        data_dir=d_dir,
        run_cargo_test=run_cargo_test,
        cargo_packages=cargo_packages,
        stress_combats=stress_combats,
        sim_backend=sim_backend,
    )
    g2, _ = run_g2_gate(
        data_dir=d_dir,
        rust_backend=rust_backend,
        require_rust_macro_env=require_rust_macro_env,
    )
    g3 = run_g3_gate(
        num_games=g3_num_games,
        candidate_placements=g3_candidate_placements,
        baseline_placements=g3_baseline_placements,
        data_dir=d_dir,
        sim_backend=sim_backend,
        use_vec_macro_env=g3_use_vec_macro_env,
        vec_batch_size=g3_vec_batch_size,
    )
    g4, eval_report = run_g4_gate(
        data_dir=d_dir,
        bench_path=bench_path,
        solver=g4_solver,
        min_accuracy=g4_min_accuracy,
        latency_budget_ms=g4_latency_budget_ms,
        max_cases_per_category=g4_max_cases_per_category,
        require_exact_1000=g4_require_exact_1000,
        sim_backend=sim_backend,
    )

    gates = {"G1": g1, "G2": g2, "G3": g3, "G4": g4}
    overall_passed = all(g.passed for g in gates.values())
    ts = utc_now_iso()

    # Record structured hash-chained audit records into TypedResearchMemory
    mem_store = TypedResearchMemory(memory_dir if memory_dir is not None else (out_path / "research_memory"))
    for gid, stage in gates.items():
        mem_store.append(
            entry_type="gate_verdict",
            patch=patch,
            payload=stage.to_dict(),
            tags=["m4", gid.lower(), "passed" if stage.passed else "failed"],
            timestamp=ts,
        )

    json_path = out_path / f"{report_basename}.json"
    md_path = out_path / f"{report_basename}.md"

    report = M4GatePipelineReport(
        schema_version=1,
        timestamp=ts,
        patch=patch,
        passed=overall_passed,
        gates=gates,
        memory_summary={},
        report_json_path=str(json_path),
        report_md_path=str(md_path),
    )

    # Record unified M4 pipeline verdict entry
    mem_store.append(
        entry_type="gate_verdict",
        patch=patch,
        payload={
            "pipeline": "M4_G1_G4",
            "passed": overall_passed,
            "gate_verdicts": {k: v.passed for k, v in gates.items()},
            "tftbench_accuracy": round(eval_report.overall_accuracy, 6),
            "tftbench_p95_ms": round(eval_report.p95_ms, 4),
            "g3_mean_lp_delta": g3.metrics.get("paired_delta", {}).get("mean_lp_delta"),
            "g3_one_sided_p": g3.metrics.get("paired_delta", {}).get("one_sided_p_value"),
            "g2_vocab_hash": g2.metrics.get("canonical_vocab_hash"),
        },
        tags=["m4", "g1-g4-pipeline", "passed" if overall_passed else "failed"],
        timestamp=ts,
    )
    report.memory_summary = mem_store.export_summary_dict()

    if memory_jsonl_out is not None:
        dest_jsonl = Path(memory_jsonl_out)
        dest_jsonl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mem_store.ledger_path, dest_jsonl)
        report.memory_summary["exported_jsonl_path"] = str(dest_jsonl)

    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(
        render_m4_gate_markdown(report, tftbench_eval=eval_report),
        encoding="utf-8",
    )
    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    repo_default = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        prog="python -m autotft_flywheel.gates_g1_g4",
        description="Run the AutoTFT Milestone M4 G1–G4 Automated Gate Pipeline.",
    )
    parser.add_argument("--repo-root", default=str(repo_default))
    parser.add_argument("--data-dir", default=str(repo_default / "data" / "s19_19.1b"))
    parser.add_argument(
        "--bench-path",
        default=str(repo_default / "data" / "tftbench" / "tftbench_s19_v1.json"),
    )
    parser.add_argument("--out-dir", default=str(repo_default / "data" / "m4_gate_report"))
    parser.add_argument("--report-basename", default="m4_gate_report")
    parser.add_argument("--memory-jsonl-out", default=None)
    parser.add_argument("--skip-cargo-test", action="store_true")
    parser.add_argument("--stress-combats", type=int, default=100_000)
    parser.add_argument("--g3-games", type=int, default=2000)
    parser.add_argument("--g3-batch-size", type=int, default=128)
    parser.add_argument("--g4-min-accuracy", type=float, default=0.80)
    parser.add_argument("--g4-latency-budget-ms", type=float, default=DEFAULT_G4_LATENCY_BUDGET_MS)
    parser.add_argument("--require-rust-macro-env", action="store_true")
    args = parser.parse_args(argv)

    rep = run_m4_gate_pipeline(
        repo_root=args.repo_root,
        data_dir=args.data_dir,
        bench_path=args.bench_path,
        out_dir=args.out_dir,
        run_cargo_test=not args.skip_cargo_test,
        stress_combats=args.stress_combats,
        require_rust_macro_env=args.require_rust_macro_env,
        g3_num_games=args.g3_games,
        g3_vec_batch_size=args.g3_batch_size,
        g4_min_accuracy=args.g4_min_accuracy,
        g4_latency_budget_ms=args.g4_latency_budget_ms,
        report_basename=args.report_basename,
        memory_jsonl_out=args.memory_jsonl_out,
    )
    print(f"[M4 G1–G4 Pipeline] Verdict: {'PASS' if rep.passed else 'FAIL'}")
    for gid in ("G1", "G2", "G3", "G4"):
        st = rep.gates[gid]
        print(f"  [{gid}] {'PASS' if st.passed else 'FAIL'} ({st.duration_sec:.2f}s)")
        for c in st.checks:
            print(f"    - [{'PASS' if c.passed else 'FAIL'}] {c.check_id}: {c.detail}")
    print(f"  JSON: {rep.report_json_path}")
    print(f"  MD:   {rep.report_md_path}")
    return 0 if rep.passed else 1


if __name__ == "__main__":
    sys.exit(main())
