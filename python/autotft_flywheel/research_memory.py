"""Versioned, append-only Typed Research Memory for the AutoTFT G1–G5 flywheel (PLAN_v3.0 §9).

Persists calibration runs, locked `SimConfig` snapshots, OOD divergence tickets,
datapack fidelity audits, G1–G5 gate verdicts, and M5 autonomous flywheel records
(league checkpoints, flywheel iterations, reality-calibrated opponent pools,
high-regret batches, 14-day patch migrations, agent work orders, and Challenger
ranked ladder snapshots) into a tamper-evident hash-chained JSONL ledger
(`memory_ledger.jsonl`) plus a fast summary index (`latest_index.json`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .g5_models import (
    G5CalibrationReport,
    G5DivergenceTicket,
    G5GateResult,
)

MEMORY_SCHEMA_VERSION = 1

VALID_ENTRY_TYPES = frozenset(
    {
        # M3 / M4 entry types (strictly preserved)
        "patch_audit",
        "calibration_run",
        "locked_sim_config",
        "ood_divergence_ticket",
        "gate_verdict",
        # M5 AutoTFT autonomous flywheel entry types
        "league_checkpoint",
        "flywheel_iteration",
        "opponent_pool_snapshot",
        "high_regret_batch",
        "patch_migration",
        "agent_work_order",
        "ranked_ladder_snapshot",
    }
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class MemoryEntry:
    """Single immutable record in the append-only `TypedResearchMemory` ledger."""

    schema_version: int
    seq: int
    entry_id: str
    timestamp: str
    entry_type: str
    patch: str
    tags: list[str]
    payload: dict[str, Any]
    payload_sha256: str
    prev_hash: str
    entry_hash: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryEntry":
        return cls(
            schema_version=int(data["schema_version"]),
            seq=int(data["seq"]),
            entry_id=str(data["entry_id"]),
            timestamp=str(data["timestamp"]),
            entry_type=str(data["entry_type"]),
            patch=str(data["patch"]),
            tags=list(data.get("tags", [])),
            payload=dict(data["payload"]),
            payload_sha256=str(data["payload_sha256"]),
            prev_hash=str(data["prev_hash"]),
            entry_hash=str(data["entry_hash"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "seq": self.seq,
            "entry_id": self.entry_id,
            "timestamp": self.timestamp,
            "entry_type": self.entry_type,
            "patch": self.patch,
            "tags": list(self.tags),
            "payload": self.payload,
            "payload_sha256": self.payload_sha256,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }


class TypedResearchMemory:
    """Versioned, append-only JSONL/JSON store for AutoTFT research artifacts.

    Every appended entry is validated against `VALID_ENTRY_TYPES`, stamped with
    a canonical SHA-256 payload digest, and hash-chained to the previous entry so
    corrupted or mutated history is caught immediately by `verify_integrity()`.
    """

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.store_dir / "memory_ledger.jsonl"
        self.index_path = self.store_dir / "latest_index.json"

    def _read_raw_entries(self) -> list[MemoryEntry]:
        if not self.ledger_path.exists():
            return []
        entries: list[MemoryEntry] = []
        with self.ledger_path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    entries.append(MemoryEntry.from_dict(json.loads(line)))
                except Exception as exc:
                    raise ValueError(
                        f"Corrupted memory ledger line {line_no} in {self.ledger_path}: {exc}"
                    ) from exc
        return entries

    def append(
        self,
        entry_type: str,
        patch: str,
        payload: dict[str, Any],
        tags: Optional[list[str]] = None,
        timestamp: Optional[str] = None,
    ) -> MemoryEntry:
        """Appends a new strongly-typed entry to the JSONL ledger and refreshes `latest_index.json`."""
        if entry_type not in VALID_ENTRY_TYPES:
            raise ValueError(
                f"Invalid entry_type {entry_type!r}; expected one of {sorted(VALID_ENTRY_TYPES)}"
            )
        existing = self._read_raw_entries()
        seq = len(existing) + 1
        prev_hash = existing[-1].entry_hash if existing else ("0" * 64)
        ts = timestamp or utc_now_iso()
        clean_tags = sorted({str(t) for t in (tags or [])})
        payload_sha = _sha256_hex(_canonical_json(payload))
        entry_id = f"mem_{seq:06d}_{entry_type}_{payload_sha[:8]}"
        chain_material = _canonical_json(
            {
                "schema_version": MEMORY_SCHEMA_VERSION,
                "seq": seq,
                "entry_id": entry_id,
                "timestamp": ts,
                "entry_type": entry_type,
                "patch": patch,
                "tags": clean_tags,
                "payload_sha256": payload_sha,
                "prev_hash": prev_hash,
            }
        )
        entry_hash = _sha256_hex(chain_material)
        entry = MemoryEntry(
            schema_version=MEMORY_SCHEMA_VERSION,
            seq=seq,
            entry_id=entry_id,
            timestamp=ts,
            entry_type=entry_type,
            patch=patch,
            tags=clean_tags,
            payload=payload,
            payload_sha256=payload_sha,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        # Append-only write to JSONL ledger.
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

        self._write_index(existing + [entry])
        return entry

    def _write_index(self, entries: list[MemoryEntry]) -> None:
        by_type: dict[str, int] = {}
        latest_by_type: dict[str, str] = {}
        latest_locked_configs: dict[str, dict[str, Any]] = {}
        latest_gate_verdicts: dict[str, dict[str, Any]] = {}
        open_ticket_ids: list[str] = []
        latest_league_checkpoints: dict[str, dict[str, Any]] = {}
        latest_opponent_pools: dict[str, dict[str, Any]] = {}
        latest_ranked_ladders: dict[str, dict[str, Any]] = {}
        latest_flywheel_iterations: dict[str, dict[str, Any]] = {}
        latest_patch_migrations: dict[str, dict[str, Any]] = {}

        for e in entries:
            by_type[e.entry_type] = by_type.get(e.entry_type, 0) + 1
            latest_by_type[e.entry_type] = e.entry_id
            if e.entry_type == "locked_sim_config":
                latest_locked_configs[e.patch] = {
                    "entry_id": e.entry_id,
                    "timestamp": e.timestamp,
                    "config_sha256": e.payload.get("config_sha256"),
                    "switches_locked_count": e.payload.get("switches_locked_count"),
                    "config": e.payload.get("sim_config_overrides"),
                }
            elif e.entry_type == "gate_verdict":
                latest_gate_verdicts[e.patch] = {
                    "entry_id": e.entry_id,
                    "timestamp": e.timestamp,
                    "passed": e.payload.get("passed"),
                    "winner_ci_consistency": e.payload.get("winner_ci_consistency"),
                    "first_cast_ci_consistency": e.payload.get("first_cast_ci_consistency"),
                    "first_cast_mae_sec": e.payload.get("first_cast_mae_sec"),
                }
            elif e.entry_type == "ood_divergence_ticket":
                if e.payload.get("status", "OPEN") == "OPEN":
                    tid = str(e.payload.get("ticket_id", e.entry_id))
                    if tid not in open_ticket_ids:
                        open_ticket_ids.append(tid)
            elif e.entry_type == "league_checkpoint":
                latest_league_checkpoints[e.patch] = {
                    "entry_id": e.entry_id,
                    "timestamp": e.timestamp,
                    "model_id": e.payload.get("model_id"),
                    "checkpoint_path": e.payload.get("checkpoint_path"),
                    "vocab_hash": e.payload.get("vocab_hash"),
                    "promoted": e.payload.get("promoted"),
                }
            elif e.entry_type == "opponent_pool_snapshot":
                latest_opponent_pools[e.patch] = {
                    "entry_id": e.entry_id,
                    "timestamp": e.timestamp,
                    "pool_version": e.payload.get("pool_version"),
                    "pool_sha256": e.payload.get("pool_sha256"),
                    "games_analyzed": e.payload.get("games_analyzed"),
                }
            elif e.entry_type == "ranked_ladder_snapshot":
                latest_ranked_ladders[e.patch] = {
                    "entry_id": e.entry_id,
                    "timestamp": e.timestamp,
                    "model_id": e.payload.get("model_id"),
                    "current_lp": e.payload.get("current_lp"),
                    "peak_lp": e.payload.get("peak_lp"),
                    "server_rank": e.payload.get("server_rank"),
                    "top10_achieved": e.payload.get("top10_achieved"),
                }
            elif e.entry_type == "flywheel_iteration":
                latest_flywheel_iterations[e.patch] = {
                    "entry_id": e.entry_id,
                    "timestamp": e.timestamp,
                    "iteration": e.payload.get("iteration"),
                    "candidate_model_id": e.payload.get("candidate_model_id"),
                    "promoted": e.payload.get("promoted"),
                }
            elif e.entry_type == "patch_migration":
                latest_patch_migrations[e.patch] = {
                    "entry_id": e.entry_id,
                    "timestamp": e.timestamp,
                    "old_patch": e.payload.get("old_patch"),
                    "new_patch": e.payload.get("new_patch"),
                    "new_vocab_hash": e.payload.get("new_vocab_hash"),
                    "passed": e.payload.get("passed"),
                }

        index_doc = {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "updated_at": utc_now_iso(),
            "total_entries": len(entries),
            "head_seq": entries[-1].seq if entries else 0,
            "head_hash": entries[-1].entry_hash if entries else ("0" * 64),
            "counts_by_type": by_type,
            "latest_by_type": latest_by_type,
            "latest_locked_configs": latest_locked_configs,
            "latest_gate_verdicts": latest_gate_verdicts,
            "open_ticket_ids": open_ticket_ids,
            "latest_league_checkpoints": latest_league_checkpoints,
            "latest_opponent_pools": latest_opponent_pools,
            "latest_ranked_ladders": latest_ranked_ladders,
            "latest_flywheel_iterations": latest_flywheel_iterations,
            "latest_patch_migrations": latest_patch_migrations,
        }
        self.index_path.write_text(
            json.dumps(index_doc, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def record_patch_audit(
        self,
        audit_report: dict[str, Any],
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        patch = str(audit_report.get("patch", "unknown"))
        return self.append(
            entry_type="patch_audit",
            patch=patch,
            payload=dict(audit_report),
            tags=tags or ["datapack", "fidelity"],
        )

    def record_calibration(
        self,
        report: G5CalibrationReport,
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        return self.append(
            entry_type="calibration_run",
            patch=report.patch,
            payload=report.to_dict(),
            tags=tags or ["g5", "9-switch-calibration"],
        )

    def record_locked_config(
        self,
        patch: str,
        sim_config_overrides: dict[str, Any],
        switches_locked_count: int,
        output_config_path: Optional[str] = None,
        source_entry_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        config_sha = _sha256_hex(_canonical_json(sim_config_overrides))
        payload = {
            "patch": patch,
            "switches_locked_count": switches_locked_count,
            "config_sha256": config_sha,
            "output_config_path": output_config_path,
            "source_entry_id": source_entry_id,
            "sim_config_overrides": sim_config_overrides,
        }
        return self.append(
            entry_type="locked_sim_config",
            patch=patch,
            payload=payload,
            tags=tags or ["g5", "locked-config"],
        )

    def record_divergence_ticket(
        self,
        ticket: G5DivergenceTicket,
        patch: str,
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        base_tags = ["g5", "ood-ticket", ticket.severity.lower(), ticket.category]
        if tags:
            base_tags.extend(tags)
        return self.append(
            entry_type="ood_divergence_ticket",
            patch=patch,
            payload=ticket.to_dict(),
            tags=base_tags,
        )

    def record_gate_verdict(
        self,
        result: G5GateResult,
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        verdict_tag = "passed" if result.passed else "failed"
        base_tags = ["g5", "gate-verdict", verdict_tag]
        if tags:
            base_tags.extend(tags)
        return self.append(
            entry_type="gate_verdict",
            patch=result.patch,
            payload=result.to_dict(),
            tags=base_tags,
        )

    # ------------------------------------------------------------------
    # M5 AutoTFT Autonomous Flywheel Typed Recording Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_payload(obj: Any) -> dict[str, Any]:
        if hasattr(obj, "to_dict") and callable(obj.to_dict):
            return dict(obj.to_dict())
        if isinstance(obj, dict):
            return dict(obj)
        raise TypeError(f"Expected dict or object with .to_dict(), got {type(obj).__name__}")

    def record_league_checkpoint(
        self,
        checkpoint: dict[str, Any] | Any,
        *,
        patch: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        payload = self._coerce_payload(checkpoint)
        resolved_patch = str(patch or payload.get("patch", "19.1b"))
        model_id = str(payload.get("model_id", "unknown"))
        role = str(payload.get("role", "main"))
        base_tags = ["m5", "league", role.lower(), model_id.lower()]
        if payload.get("promoted"):
            base_tags.append("promoted")
        if tags:
            base_tags.extend(tags)
        return self.append(
            entry_type="league_checkpoint",
            patch=resolved_patch,
            payload=payload,
            tags=base_tags,
        )

    def record_flywheel_iteration(
        self,
        iteration_summary: dict[str, Any] | Any,
        *,
        patch: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        payload = self._coerce_payload(iteration_summary)
        resolved_patch = str(patch or payload.get("patch", "19.1b"))
        it_num = payload.get("iteration", 0)
        base_tags = ["m5", "flywheel-iteration", f"iter-{it_num}"]
        if payload.get("promoted"):
            base_tags.append("promoted")
        if tags:
            base_tags.extend(tags)
        return self.append(
            entry_type="flywheel_iteration",
            patch=resolved_patch,
            payload=payload,
            tags=base_tags,
        )

    def record_opponent_pool(
        self,
        pool_snapshot: dict[str, Any] | Any,
        *,
        patch: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        payload = self._coerce_payload(pool_snapshot)
        resolved_patch = str(patch or payload.get("patch", "19.1b"))
        if "pool_sha256" not in payload:
            payload["pool_sha256"] = _sha256_hex(_canonical_json(payload))
        ver = payload.get("pool_version", "v1")
        base_tags = ["m5", "opponent-pool", f"pool-{ver}"]
        if tags:
            base_tags.extend(tags)
        return self.append(
            entry_type="opponent_pool_snapshot",
            patch=resolved_patch,
            payload=payload,
            tags=base_tags,
        )

    def record_high_regret_batch(
        self,
        batch_summary: dict[str, Any] | Any,
        *,
        patch: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        payload = self._coerce_payload(batch_summary)
        resolved_patch = str(patch or payload.get("patch", "19.1b"))
        base_tags = ["m5", "high-regret"]
        if tags:
            base_tags.extend(tags)
        return self.append(
            entry_type="high_regret_batch",
            patch=resolved_patch,
            payload=payload,
            tags=base_tags,
        )

    def record_work_order(
        self,
        work_order: dict[str, Any] | Any,
        *,
        patch: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        payload = self._coerce_payload(work_order)
        resolved_patch = str(patch or payload.get("patch", "19.1b"))
        target_agent = str(payload.get("target_agent", "unknown")).lower()
        priority = str(payload.get("priority", "P1")).lower()
        base_tags = ["m5", "work-order", target_agent, priority]
        if tags:
            base_tags.extend(tags)
        return self.append(
            entry_type="agent_work_order",
            patch=resolved_patch,
            payload=payload,
            tags=base_tags,
        )

    def record_patch_migration(
        self,
        migration_report: dict[str, Any] | Any,
        *,
        patch: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        payload = self._coerce_payload(migration_report)
        resolved_patch = str(patch or payload.get("new_patch") or payload.get("patch", "19.2a"))
        verdict = "passed" if payload.get("passed", False) else "failed"
        base_tags = ["m5", "patch-migration", verdict]
        if tags:
            base_tags.extend(tags)
        return self.append(
            entry_type="patch_migration",
            patch=resolved_patch,
            payload=payload,
            tags=base_tags,
        )

    def record_ranked_ladder(
        self,
        ladder_snapshot: dict[str, Any] | Any,
        *,
        patch: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> MemoryEntry:
        payload = self._coerce_payload(ladder_snapshot)
        resolved_patch = str(patch or payload.get("patch", "19.1b"))
        base_tags = ["m5", "ranked-ladder"]
        if payload.get("top10_achieved"):
            base_tags.append("challenger-top10")
        if tags:
            base_tags.extend(tags)
        return self.append(
            entry_type="ranked_ladder_snapshot",
            patch=resolved_patch,
            payload=payload,
            tags=base_tags,
        )

    def get_latest_entry(
        self,
        entry_type: str,
        patch: Optional[str] = None,
    ) -> Optional[MemoryEntry]:
        entries = self.list_entries(entry_type=entry_type, patch=patch)
        return entries[-1] if entries else None

    def list_entries(
        self,
        entry_type: Optional[str] = None,
        patch: Optional[str] = None,
    ) -> list[MemoryEntry]:
        entries = self._read_raw_entries()
        out: list[MemoryEntry] = []
        for e in entries:
            if entry_type is not None and e.entry_type != entry_type:
                continue
            if patch is not None and e.patch != patch:
                continue
            out.append(e)
        return out

    def get_latest_locked_config(self, patch: Optional[str] = None) -> Optional[dict[str, Any]]:
        entries = self.list_entries(entry_type="locked_sim_config", patch=patch)
        if not entries:
            return None
        return dict(entries[-1].payload["sim_config_overrides"])

    def get_open_tickets(self, patch: Optional[str] = None) -> list[G5DivergenceTicket]:
        entries = self.list_entries(entry_type="ood_divergence_ticket", patch=patch)
        tickets: list[G5DivergenceTicket] = []
        for e in entries:
            if e.payload.get("status", "OPEN") == "OPEN":
                tickets.append(G5DivergenceTicket.from_dict(e.payload))
        return tickets

    def verify_integrity(self) -> tuple[bool, list[str]]:
        """Verifies sequence monotonicity, payload SHA-256 digests, and hash chain links."""
        errors: list[str] = []
        try:
            entries = self._read_raw_entries()
        except Exception as exc:
            return False, [str(exc)]

        expected_prev = "0" * 64
        for idx, entry in enumerate(entries, start=1):
            if entry.seq != idx:
                errors.append(f"Entry {entry.entry_id}: expected seq={idx}, found {entry.seq}")
            if entry.entry_type not in VALID_ENTRY_TYPES:
                errors.append(f"Entry {entry.entry_id}: unknown entry_type {entry.entry_type!r}")
            if entry.prev_hash != expected_prev:
                errors.append(
                    f"Entry {entry.entry_id}: broken hash chain (expected prev_hash={expected_prev[:12]}, got {entry.prev_hash[:12]})"
                )
            actual_payload_sha = _sha256_hex(_canonical_json(entry.payload))
            if actual_payload_sha != entry.payload_sha256:
                errors.append(
                    f"Entry {entry.entry_id}: payload digest mismatch (stored={entry.payload_sha256[:12]}, actual={actual_payload_sha[:12]})"
                )
            chain_material = _canonical_json(
                {
                    "schema_version": entry.schema_version,
                    "seq": entry.seq,
                    "entry_id": entry.entry_id,
                    "timestamp": entry.timestamp,
                    "entry_type": entry.entry_type,
                    "patch": entry.patch,
                    "tags": entry.tags,
                    "payload_sha256": entry.payload_sha256,
                    "prev_hash": entry.prev_hash,
                }
            )
            actual_entry_hash = _sha256_hex(chain_material)
            if actual_entry_hash != entry.entry_hash:
                errors.append(
                    f"Entry {entry.entry_id}: entry hash mismatch (stored={entry.entry_hash[:12]}, actual={actual_entry_hash[:12]})"
                )
            expected_prev = entry.entry_hash

        return len(errors) == 0, errors

    def export_summary_dict(self) -> dict[str, Any]:
        ok, errors = self.verify_integrity()
        entries = self._read_raw_entries()
        counts: dict[str, int] = {}
        for e in entries:
            counts[e.entry_type] = counts.get(e.entry_type, 0) + 1
        return {
            "store_dir": str(self.store_dir),
            "ledger_path": str(self.ledger_path),
            "index_path": str(self.index_path),
            "integrity_ok": ok,
            "integrity_errors": errors,
            "total_entries": len(entries),
            "counts_by_type": counts,
            "head_hash": entries[-1].entry_hash if entries else ("0" * 64),
        }
