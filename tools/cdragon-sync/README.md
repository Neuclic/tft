# `tools/cdragon-sync` — CommunityDragon Extraction, Patch Diffing & S19 Curation Toolkit

Pure Python 3.11 (stdlib-only, zero external dependencies) data pipeline for extracting, diffing, curating, and validating `tft-schema` JSON data packs across 14-day TFT patch cycles (PLAN_v3.0 §5 & §11 M2).

## Files

| Script / Module | Purpose |
| :--- | :--- |
| `sync_cdragon.py` | Extracts draft `manifest.json`, `champions.json`, `items.json`, `traits_and_augments.json`, and `macro_rules.json` from CommunityDragon (`--live` or offline `--input`), with optional `--overlay` preservation of curated `exact` entries. |
| `diff_patch.py` | Compares two data pack directories (e.g., `19.1` vs `19.1b`), outputs machine-readable JSON diff + Markdown changelog with `BUFF`/`NERF`/`ADJUST` tags, and optionally downgrades `fidelity` flags (`approx` / `todo`) on changed entries. |
| `generate_s19_pack.py` | Deterministic, auditable curation builder that emits the complete `data/s19_19.1b/` Set 19 (*Prismatic Tour*) data pack + 4 showcase matchup scenarios and runs full integrity validation. |
| `schema_contract.py` | Pure-Python mirror of `crates/tft-schema` validation contracts and `FidelityAuditReport` counters. |
| `tests/test_cdragon_sync.py` | Automated `unittest` suite covering CDragon fixture extraction, overlay merging, live fallback, patch diffing, and full `data/s19_19.1b/` contract checks. |

---

## Quick Usage

### 1. Live CommunityDragon Sync (with safe offline fallback)

```powershell
python E:\TFT\tools\cdragon-sync\sync_cdragon.py `
  --live `
  --cdragon-patch latest `
  --lang en_us `
  --timeout 15 `
  --fallback E:\TFT\tools\cdragon-sync\tests\fixtures\cdragon_s19_sample.json `
  --set 19 `
  --patch 19.1b `
  --overlay E:\TFT\data\s19_19.1b `
  --out E:\TFT\data\draft_19_1b
```

### 2. Offline / Deterministic Extraction from Local Dump

```powershell
python E:\TFT\tools\cdragon-sync\sync_cdragon.py `
  --input E:\TFT\tools\cdragon-sync\tests\fixtures\cdragon_s19_sample.json `
  --set 19 `
  --patch 19.1b `
  --out E:\TFT\data\draft_offline
```

### 3. Patch-to-Patch Diff & Re-Verification Flagging

```powershell
python E:\TFT\tools\cdragon-sync\diff_patch.py `
  --old E:\TFT\data\s19_19.1 `
  --new E:\TFT\data\s19_19.1b `
  --json-out E:\TFT\data\diff_19.1_to_19.1b.json `
  --md-out E:\TFT\data\CHANGELOG_19.1b.md `
  --apply-flags E:\TFT\data\s19_19.1b
```

### 4. Regenerate & Audit Canonical `data/s19_19.1b/` Pack

```powershell
python E:\TFT\tools\cdragon-sync\generate_s19_pack.py
```

### 5. Run Automated Test Suite

```powershell
python -m unittest discover -s E:\TFT\tools\cdragon-sync\tests -v
```

---

## 14-Day Patch & LLM Curation Workflow (M2 -> M3 G5 Loop)

1. **Extract**: Run `sync_cdragon.py --live --overlay data/s19_<prev> --out data/s19_<next>`.
   - Curated `exact` champion `AbilityStep` bytecode and item triggers are preserved automatically.
   - Any unit/item whose base stats or modifiers shifted is automatically flagged `"fidelity": "approx"`.
   - Newly added units/items receive a compilable draft skeleton flagged `"fidelity": "todo"`.
2. **Diff**: Run `diff_patch.py --old data/s19_<prev> --new data/s19_<next> --md-out CHANGELOG.md`.
   - Generates the prioritized **Re-Verification Queue** separating numeric-only tweaks (`approx`) from structural/mechanic reworks (`todo`).
3. **Curate**: Update `generate_s19_pack.py` (or the target JSON tables) for queued entries, promoting verified bytecode/triggers to `"fidelity": "exact"`.
4. **Gate**: Validate with `python -m unittest discover -s E:\TFT\tools\cdragon-sync\tests` and `cargo test -p tft-schema` (G1/G2) before G5 live combat replay calibration.
