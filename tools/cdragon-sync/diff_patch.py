#!/usr/bin/env python3
"""Patch-to-patch numeric & structural diff tool for TFT data packs.

Compares two `tft-schema` data pack directories (e.g. `data/s19_19.1/` vs
`data/s19_19.1b/`), emits a machine-readable JSON diff and a human-readable
Markdown changelog highlighting buffed/nerfed stats, spell variables, item
modifiers, and trait breakpoints, and flags changed entries for re-verification
(`fidelity -> approx` for numeric shifts, `fidelity -> todo` for structural changes).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Stats where a lower number is a buff (e.g. lower max mana or faster lock/move time).
LOWER_IS_BETTER_KEYS: frozenset[str] = frozenset(
    {
        "max_mana",
        "mana_lock_sec",
        "base_move_sec_per_hex",
        "attack_windup_ratio",
        "min_units",
        "duration_sec_icd",
    }
)


def _load_pack(pack_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fname in (
        "manifest.json",
        "champions.json",
        "items.json",
        "traits_and_augments.json",
        "macro_rules.json",
    ):
        p = pack_dir / fname
        if p.exists():
            out[fname] = json.loads(p.read_text(encoding="utf-8"))
        else:
            out[fname] = None
    return out


def _classify_numeric_change(field: str, old: float, new: float) -> str:
    if abs(new - old) < 1e-9:
        return "UNCHANGED"
    leaf = field.split(".")[-1].split("[")[0]
    lower_good = leaf in LOWER_IS_BETTER_KEYS
    if new > old:
        return "NERF" if lower_good else "BUFF"
    return "BUFF" if lower_good else "NERF"


def _pct_delta(old: float, new: float) -> float | None:
    if abs(old) < 1e-9:
        return None
    return round(100.0 * (new - old) / abs(old), 2)


def _diff_number(field: str, old: float, new: float) -> dict[str, Any] | None:
    if abs(float(old) - float(new)) < 1e-6:
        return None
    return {
        "field": field,
        "old": old,
        "new": new,
        "delta": round(float(new) - float(old), 4),
        "pct_delta": _pct_delta(float(old), float(new)),
        "direction": _classify_numeric_change(field, float(old), float(new)),
    }


def _diff_star_array(field: str, old: list[float], new: list[float]) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    max_len = max(len(old), len(new))
    if len(old) != len(new):
        changes.append(
            {
                "field": field,
                "old": old,
                "new": new,
                "delta": None,
                "pct_delta": None,
                "direction": "ADJUST",
            }
        )
        return changes
    for idx in range(max_len):
        c = _diff_number(f"{field}[{idx + 1}*]", float(old[idx]), float(new[idx]))
        if c:
            changes.append(c)
    return changes


def _diff_modifiers(
    old_mods: list[dict[str, Any]], new_mods: list[dict[str, Any]], prefix: str = "modifiers"
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    numeric: list[dict[str, Any]] = []
    structural: list[dict[str, Any]] = []
    old_map = {m["stat"]: float(m["value"]) for m in old_mods}
    new_map = {m["stat"]: float(m["value"]) for m in new_mods}
    for stat in sorted(set(old_map) | set(new_map)):
        if stat not in old_map:
            structural.append(
                {"field": f"{prefix}.{stat}", "old": None, "new": new_map[stat], "direction": "ADDED"}
            )
        elif stat not in new_map:
            structural.append(
                {"field": f"{prefix}.{stat}", "old": old_map[stat], "new": None, "direction": "REMOVED"}
            )
        else:
            c = _diff_number(f"{prefix}.{stat}", old_map[stat], new_map[stat])
            if c:
                numeric.append(c)
    return numeric, structural


def _summarize_direction(numeric: list[dict[str, Any]], structural: list[dict[str, Any]]) -> str:
    dirs = {c["direction"] for c in numeric}
    if structural:
        return "ADJUST"
    if dirs == {"BUFF"}:
        return "BUFF"
    if dirs == {"NERF"}:
        return "NERF"
    return "ADJUST"


def diff_champions(
    old_list: list[dict[str, Any]], new_list: list[dict[str, Any]]
) -> dict[str, Any]:
    old_map = {c["id"]: c for c in old_list}
    new_map = {c["id"]: c for c in new_list}
    added = sorted(set(new_map) - set(old_map))
    removed = sorted(set(old_map) - set(new_map))
    changed: list[dict[str, Any]] = []

    for cid in sorted(set(old_map) & set(new_map)):
        oc = old_map[cid]
        nc = new_map[cid]
        numeric: list[dict[str, Any]] = []
        structural: list[dict[str, Any]] = []

        for meta_key in ("cost", "role", "traits", "unlock_condition"):
            if oc.get(meta_key) != nc.get(meta_key):
                structural.append(
                    {
                        "field": meta_key,
                        "old": oc.get(meta_key),
                        "new": nc.get(meta_key),
                        "direction": "ADJUST",
                    }
                )

        os_ = oc.get("stats", {})
        ns_ = nc.get("stats", {})
        for arr_key in ("hp", "ad"):
            numeric.extend(_diff_star_array(f"stats.{arr_key}", os_.get(arr_key, []), ns_.get(arr_key, [])))
        for scalar_key in (
            "base_ap",
            "armor",
            "mr",
            "attack_speed",
            "attack_windup_ratio",
            "range_hex",
            "crit_rate",
            "start_mana",
            "max_mana",
        ):
            ov = os_.get(scalar_key)
            nv = ns_.get(scalar_key)
            if isinstance(ov, (int, float)) and isinstance(nv, (int, float)):
                c = _diff_number(f"stats.{scalar_key}", float(ov), float(nv))
                if c:
                    numeric.append(c)

        osp = oc.get("spell", {})
        nsp = nc.get("spell", {})
        if isinstance(osp.get("mana_lock_sec"), (int, float)) and isinstance(
            nsp.get("mana_lock_sec"), (int, float)
        ):
            c = _diff_number(
                "spell.mana_lock_sec", float(osp["mana_lock_sec"]), float(nsp["mana_lock_sec"])
            )
            if c:
                numeric.append(c)

        ovars = osp.get("vars", {})
        nvars = nsp.get("vars", {})
        for vk in sorted(set(ovars) | set(nvars)):
            if vk not in ovars:
                structural.append({"field": f"spell.vars.{vk}", "old": None, "new": nvars[vk], "direction": "ADDED"})
            elif vk not in nvars:
                structural.append({"field": f"spell.vars.{vk}", "old": ovars[vk], "new": None, "direction": "REMOVED"})
            else:
                numeric.extend(_diff_star_array(f"spell.vars.{vk}", ovars[vk], nvars[vk]))

        if osp.get("steps") != nsp.get("steps"):
            structural.append(
                {
                    "field": "spell.steps",
                    "old": f"{len(osp.get('steps', []))} steps",
                    "new": f"{len(nsp.get('steps', []))} steps",
                    "direction": "ADJUST",
                }
            )
        if osp.get("cc_policy") != nsp.get("cc_policy"):
            structural.append(
                {
                    "field": "spell.cc_policy",
                    "old": osp.get("cc_policy"),
                    "new": nsp.get("cc_policy"),
                    "direction": "ADJUST",
                }
            )

        if numeric or structural:
            recommended_fidelity = "todo" if structural else "approx"
            changed.append(
                {
                    "id": cid,
                    "name": nc.get("name", cid),
                    "summary": _summarize_direction(numeric, structural),
                    "recommended_fidelity": recommended_fidelity,
                    "numeric_changes": numeric,
                    "structural_changes": structural,
                }
            )

    return {"added": added, "removed": removed, "changed": changed}


def diff_items(
    old_list: list[dict[str, Any]], new_list: list[dict[str, Any]]
) -> dict[str, Any]:
    old_map = {i["id"]: i for i in old_list}
    new_map = {i["id"]: i for i in new_list}
    added = sorted(set(new_map) - set(old_map))
    removed = sorted(set(old_map) - set(new_map))
    changed: list[dict[str, Any]] = []

    for iid in sorted(set(old_map) & set(new_map)):
        oi = old_map[iid]
        ni = new_map[iid]
        numeric, structural = _diff_modifiers(oi.get("modifiers", []), ni.get("modifiers", []))
        for key in ("category", "unique", "recipe", "grants_trait", "triggers", "interceptors"):
            if oi.get(key) != ni.get(key):
                structural.append(
                    {
                        "field": key,
                        "old": oi.get(key) if key not in ("triggers", "interceptors") else f"{len(oi.get(key, []))} entries",
                        "new": ni.get(key) if key not in ("triggers", "interceptors") else f"{len(ni.get(key, []))} entries",
                        "direction": "ADJUST",
                    }
                )
        if numeric or structural:
            changed.append(
                {
                    "id": iid,
                    "name": ni.get("name", iid),
                    "summary": _summarize_direction(numeric, structural),
                    "recommended_fidelity": "todo" if structural else "approx",
                    "numeric_changes": numeric,
                    "structural_changes": structural,
                }
            )

    return {"added": added, "removed": removed, "changed": changed}


def diff_traits(
    old_list: list[dict[str, Any]], new_list: list[dict[str, Any]]
) -> dict[str, Any]:
    old_map = {t["id"]: t for t in old_list}
    new_map = {t["id"]: t for t in new_list}
    added = sorted(set(new_map) - set(old_map))
    removed = sorted(set(old_map) - set(new_map))
    changed: list[dict[str, Any]] = []

    for tid in sorted(set(old_map) & set(new_map)):
        ot = old_map[tid]
        nt = new_map[tid]
        numeric: list[dict[str, Any]] = []
        structural: list[dict[str, Any]] = []

        obps = {bp["min_units"]: bp for bp in ot.get("breakpoints", [])}
        nbps = {bp["min_units"]: bp for bp in nt.get("breakpoints", [])}
        if set(obps.keys()) != set(nbps.keys()):
            structural.append(
                {
                    "field": "breakpoints.tiers",
                    "old": sorted(obps.keys()),
                    "new": sorted(nbps.keys()),
                    "direction": "ADJUST",
                }
            )
        for tier in sorted(set(obps) & set(nbps)):
            obp = obps[tier]
            nbp = nbps[tier]
            num_m, str_m = _diff_modifiers(
                obp.get("modifiers", []), nbp.get("modifiers", []), prefix=f"bp({tier}).modifiers"
            )
            numeric.extend(num_m)
            structural.extend(str_m)
            c = _diff_number(
                f"bp({tier}).holder_multiplier",
                float(obp.get("holder_multiplier", 1.0)),
                float(nbp.get("holder_multiplier", 1.0)),
            )
            if c:
                numeric.append(c)
            for k in ("target_scope", "triggers", "macro_hooks"):
                if obp.get(k) != nbp.get(k):
                    structural.append(
                        {"field": f"bp({tier}).{k}", "old": obp.get(k), "new": nbp.get(k), "direction": "ADJUST"}
                    )

        if numeric or structural:
            changed.append(
                {
                    "id": tid,
                    "name": nt.get("name", tid),
                    "summary": _summarize_direction(numeric, structural),
                    "recommended_fidelity": "todo" if structural else "approx",
                    "numeric_changes": numeric,
                    "structural_changes": structural,
                }
            )

    return {"added": added, "removed": removed, "changed": changed}


def diff_augments(
    old_list: list[dict[str, Any]], new_list: list[dict[str, Any]]
) -> dict[str, Any]:
    old_map = {a["id"]: a for a in old_list}
    new_map = {a["id"]: a for a in new_list}
    added = sorted(set(new_map) - set(old_map))
    removed = sorted(set(old_map) - set(new_map))
    changed: list[dict[str, Any]] = []

    for aid in sorted(set(old_map) & set(new_map)):
        oa = old_map[aid]
        na = new_map[aid]
        numeric, structural = _diff_modifiers(oa.get("modifiers", []), na.get("modifiers", []))
        for key in ("tier", "kind", "target_scope", "triggers", "macro_hooks"):
            if oa.get(key) != na.get(key):
                structural.append({"field": key, "old": oa.get(key), "new": na.get(key), "direction": "ADJUST"})
        if numeric or structural:
            changed.append(
                {
                    "id": aid,
                    "name": na.get("name", aid),
                    "summary": _summarize_direction(numeric, structural),
                    "recommended_fidelity": "todo" if structural else "approx",
                    "numeric_changes": numeric,
                    "structural_changes": structural,
                }
            )

    return {"added": added, "removed": removed, "changed": changed}


def compute_pack_diff(old_dir: Path, new_dir: Path) -> dict[str, Any]:
    """Computes full structured diff between two TFT data pack directories."""
    old_pack = _load_pack(old_dir)
    new_pack = _load_pack(new_dir)

    old_manifest = old_pack["manifest.json"] or {}
    new_manifest = new_pack["manifest.json"] or {}

    champions_diff = diff_champions(
        old_pack["champions.json"] or [], new_pack["champions.json"] or []
    )
    items_diff = diff_items(old_pack["items.json"] or [], new_pack["items.json"] or [])

    old_ta = old_pack["traits_and_augments.json"] or {"traits": [], "augments": []}
    new_ta = new_pack["traits_and_augments.json"] or {"traits": [], "augments": []}
    traits_diff = diff_traits(old_ta.get("traits", []), new_ta.get("traits", []))
    augments_diff = diff_augments(old_ta.get("augments", []), new_ta.get("augments", []))

    manifest_changes: list[dict[str, Any]] = []
    if old_manifest.get("overtime") != new_manifest.get("overtime"):
        manifest_changes.append(
            {"field": "overtime", "old": old_manifest.get("overtime"), "new": new_manifest.get("overtime")}
        )
    if old_manifest.get("roles") != new_manifest.get("roles"):
        manifest_changes.append({"field": "roles", "old": "changed", "new": "changed"})

    macro_changes: list[dict[str, Any]] = []
    om = old_pack["macro_rules.json"] or {}
    nm = new_pack["macro_rules.json"] or {}
    for mk in ("pool_sizes", "shop_odds", "xp_to_next_level", "stage_player_damage", "unlockable_champions"):
        if om.get(mk) != nm.get(mk):
            macro_changes.append({"field": mk, "changed": True})

    reverify_queue: list[dict[str, str]] = []
    for bucket_name, bucket in (
        ("champion", champions_diff),
        ("item", items_diff),
        ("trait", traits_diff),
        ("augment", augments_diff),
    ):
        for added_id in bucket["added"]:
            reverify_queue.append(
                {"table": bucket_name, "id": added_id, "reason": "added", "recommended_fidelity": "todo"}
            )
        for ch in bucket["changed"]:
            reverify_queue.append(
                {
                    "table": bucket_name,
                    "id": ch["id"],
                    "reason": "structural" if ch["structural_changes"] else "numeric",
                    "recommended_fidelity": ch["recommended_fidelity"],
                }
            )

    return {
        "old_patch": old_manifest.get("patch", old_dir.name),
        "new_patch": new_manifest.get("patch", new_dir.name),
        "set_id": new_manifest.get("set_id", "S19"),
        "manifest_changes": manifest_changes,
        "macro_changes": macro_changes,
        "champions": champions_diff,
        "items": items_diff,
        "traits": traits_diff,
        "augments": augments_diff,
        "reverify_queue": reverify_queue,
    }


def render_markdown_changelog(diff: dict[str, Any]) -> str:
    """Renders a structured patch diff as a clean human-readable Markdown changelog."""
    lines = [
        f"# TFT {diff['set_id']} Patch Diff: `{diff['old_patch']}` -> `{diff['new_patch']}`",
        "",
        "## Summary",
        "",
        f"- **Champions**: +{len(diff['champions']['added'])} added, "
        f"-{len(diff['champions']['removed'])} removed, "
        f"{len(diff['champions']['changed'])} changed",
        f"- **Items**: +{len(diff['items']['added'])} added, "
        f"-{len(diff['items']['removed'])} removed, "
        f"{len(diff['items']['changed'])} changed",
        f"- **Traits**: +{len(diff['traits']['added'])} added, "
        f"-{len(diff['traits']['removed'])} removed, "
        f"{len(diff['traits']['changed'])} changed",
        f"- **Augments**: +{len(diff['augments']['added'])} added, "
        f"-{len(diff['augments']['removed'])} removed, "
        f"{len(diff['augments']['changed'])} changed",
        f"- **Entries flagged for re-verification**: {len(diff['reverify_queue'])}",
        "",
    ]

    def _emit_section(title: str, bucket: dict[str, Any]) -> None:
        if not (bucket["added"] or bucket["removed"] or bucket["changed"]):
            return
        lines.append(f"## {title}")
        lines.append("")
        if bucket["added"]:
            lines.append(f"**Added**: {', '.join(f'`{x}`' for x in bucket['added'])}")
            lines.append("")
        if bucket["removed"]:
            lines.append(f"**Removed**: {', '.join(f'`{x}`' for x in bucket['removed'])}")
            lines.append("")
        for entry in bucket["changed"]:
            badge = entry["summary"]
            rec = entry["recommended_fidelity"]
            lines.append(f"### `{entry['id']}` ({entry['name']}) — **{badge}** (flag: `{rec}`)")
            for nc in entry["numeric_changes"]:
                pct = f" ({nc['pct_delta']:+.1f}%)" if nc["pct_delta"] is not None else ""
                lines.append(
                    f"- `{nc['field']}`: `{nc['old']}` -> `{nc['new']}`{pct} **[{nc['direction']}]**"
                )
            for sc in entry["structural_changes"]:
                lines.append(
                    f"- `{sc['field']}`: `{sc['old']}` -> `{sc['new']}` **[{sc['direction']}]**"
                )
            lines.append("")

    _emit_section("Champions", diff["champions"])
    _emit_section("Items", diff["items"])
    _emit_section("Traits", diff["traits"])
    _emit_section("Augments", diff["augments"])

    if diff["reverify_queue"]:
        lines.extend(
            [
                "## Re-Verification Queue (`fidelity -> approx / todo`)",
                "",
                "| Table | ID | Change Type | Recommended Fidelity |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for item in diff["reverify_queue"]:
            lines.append(
                f"| {item['table']} | `{item['id']}` | {item['reason']} | `{item['recommended_fidelity']}` |"
            )
        lines.append("")

    return "\n".join(lines)


def apply_reverify_flags(diff: dict[str, Any], target_dir: Path) -> int:
    """Downgrades `fidelity` in `target_dir` JSON files for all changed/added entries."""
    queue_by_table: dict[str, dict[str, str]] = {}
    for entry in diff["reverify_queue"]:
        queue_by_table.setdefault(entry["table"], {})[entry["id"]] = entry["recommended_fidelity"]

    updated = 0
    for table, fname in (("champion", "champions.json"), ("item", "items.json")):
        if table not in queue_by_table:
            continue
        p = target_dir / fname
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for row in data:
            rec = queue_by_table[table].get(row.get("id"))
            if rec and row.get("fidelity") != rec:
                row["fidelity"] = rec
                updated += 1
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ta_path = target_dir / "traits_and_augments.json"
    if ta_path.exists() and ("trait" in queue_by_table or "augment" in queue_by_table):
        ta = json.loads(ta_path.read_text(encoding="utf-8"))
        for table, key in (("trait", "traits"), ("augment", "augments")):
            for row in ta.get(key, []):
                rec = queue_by_table.get(table, {}).get(row.get("id"))
                if rec and row.get("fidelity") != rec:
                    row["fidelity"] = rec
                    updated += 1
        ta_path.write_text(json.dumps(ta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return updated


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute numeric & structural patch diff between two TFT data packs."
    )
    parser.add_argument("--old", type=Path, required=True, help="Baseline patch data pack directory")
    parser.add_argument("--new", type=Path, required=True, help="New patch data pack directory")
    parser.add_argument("--json-out", type=Path, default=None, help="Output path for JSON diff")
    parser.add_argument("--md-out", type=Path, default=None, help="Output path for Markdown changelog")
    parser.add_argument(
        "--apply-flags",
        type=Path,
        default=None,
        help="Optional target pack directory to downgrade fidelity flags on changed entries",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.old.is_dir() or not args.new.is_dir():
        print("[diff-patch] ERROR: both --old and --new must be valid directories.", file=sys.stderr)
        return 2

    diff = compute_pack_diff(args.old, args.new)
    md = render_markdown_changelog(diff)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(diff, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    if args.apply_flags:
        count = apply_reverify_flags(diff, args.apply_flags)
        print(f"[diff-patch] Updated fidelity flags on {count} entries in {args.apply_flags}")

    if not args.json_out and not args.md_out:
        print(md)
    else:
        print(
            f"[diff-patch] {diff['old_patch']} -> {diff['new_patch']}: "
            f"{len(diff['reverify_queue'])} entries flagged for re-verification."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
