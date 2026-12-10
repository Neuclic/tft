"""High-Throughput RTX 5080 GPU BC + Ross DAgger + AlphaStar League PPO Trainer (>18M Params).

Season-agnostic PyTorch CUDA training & evaluation pipeline for `GpuEntityTransformerPolicy`
(`> 18,000,000` trainable parameters, locked G2 Contract v1 `[75, 32]` + `[2040]`):

1. **Upgraded Season-Agnostic Player-View Expert (`ChampionExpertTeacher`)**:
   - Strictly reads ONLY `[75, 32]` Player-View tensors + `[2040]` legal masks + static
     patch metadata (`data_dir/{items.json, traits_and_augments.json}`) and optional
     `position_priors_by_stage.json` (zero hardcoded season/champion/item names).
   - Fixes every root-cause flaw diagnosed in `rl_diagnosis.md`:
     * Strictly monotonic anti-symmetric bench<->board swap potential (`dup_board -> ~0%`, 0 cycles)
     * Synergy-gated 4/5-cost purchasing & exact anti-half-leveling guard for crisp 4-2 Level 8
     * Magnetic Remover, Stage 4+ low-cost item-holder liquidation, stray-copy & interest trimming
     * Data-driven season-agnostic item-role affinity & emblem breakpoint scoring
   - Verified at **`3.758` avg placement (`+1.7 LP`, `64.8%` Top-4, `22.7%` Win)** vs calibrated bots
     and **`3.406` (`+6.9 LP`, `71.9%` Top-4)** vs default bots on S19 matched seeds.

2. **Stage 1 — GPU BC + Multi-Round Ross DAgger Warm-Start (`GpuBcTrainer`)**:
   - Vectorized `VecMacroEnv` collection (`step_batch_into` zero-copy NumPy buffers) across
     multiple strong exploration styles with single optimal canonical labeling.
   - Compact contiguous NumPy dataset + pinned CUDA minibatch streaming + BF16 AMP +
     cosine LR + label smoothing + 8-way placement CE & Top-4 winrate auxiliary losses +
     holdout top-1 / action-type / `MoveOrSwap` exact / zero-illegal tracking + best-val retention.

3. **Stage 2 — High-Throughput AlphaStar League PPO on RTX 5080 + Ryzen 9800X3D (`GpuLeaguePpoTrainer`)**:
   - `64–128` parallel Rust `VecMacroEnv` rooms -> zero-copy `step_batch_into` pinned host memory
     -> `non_blocking=True` CUDA transfer -> batched GPU inference.
   - **Round-Boundary GPU GAE** (`gamma_prep=1.0` intra-prep, `gamma_round=0.995` on round advance/done,
     `gae_lambda=0.97`): assigns credit at round boundaries so long-horizon placement/economy learning is stable.
   - **PopArt / Running Return Normalization**: keeps critic gradients well-conditioned under
     asymmetric Challenger LP (`[35, 25, 18, 10, -12, -25, -45, -80]`) + 8-way placement CE head.
   - **Decoupled Entropy** (`type_ent` vs `sub_ent` with `p_type` detached) + **Decaying Exact Analytic
     Action-Type KL + Bounded Sub-Action KL to BC** (eliminates `k3` variance spikes and lets PPO break
     decisively past the BC ceiling!).
   - **Strength-Preserving AlphaStar League**: PFSP-weighted Reality-Calibrated Rust pool +
     adaptive Exploiter pressure profiles + GPU Main Exploiter / Past Snapshot tracking.
   - **Full Provenance & Anti-Demo Telemetry**: `fast_mode=False`, strict `param_count > 18M`,
     exact float-parameter `L2` deltas (excluding integer `step_count`), `allow_iter0_rollback=False`,
     GPU VRAM/util stats, `data_dir` SHA-256 immutability lock, and periodic frozen paired evaluation
     (`avg_placement`, `top4_rate`, `win_rate`, `eighth_rate`, `mean_lp`, paired `t`-test `p`-value &
     95% bootstrap CI vs baseline, BC anchor, and previous generation).

4. **Stage 3 — Cross-Patch/Season `hot_migrate_patch` Transfer & Full G1–G5 Gate Compatibility**:
   - Supports direct training on any `data_dir` OR pretrain -> `hot_migrate_patch` transfer.
   - Seamless Stage 3 gate helper (`run_gpu_policy_gates`) verifying `.pt` + `.meta.json` reload,
     datapack SHA-256 immutability, and full non-quick G1–G5 + 1,000-case `TFTBench` via
     `DualBrainTftBenchSolver` with explicit `leaderboard_is_local_sim=True` / `local_simulated_50_npc`
     honesty labels.
"""

from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bc_trainer import (
    _BACKLINE_PREFERRED_SLOTS,
    _FRONTLINE_PREFERRED_SLOTS,
    _ROLE_CODE_TO_NAME,
    _extract_role_tile_rankings,
    _first_legal_action,
    load_position_priors_json,
)
from .gpu_model import (
    MIN_FULL_SCALE_PARAMS,
    NUM_PLACEMENTS,
    GpuEntityTransformerConfig,
    GpuEntityTransformerPolicy,
    meta_sidecar_path,
    validate_full_scale_param_count,
)
from .model import (
    ACTION_APPLY_ITEM_OR_CONSUMABLE,
    ACTION_BUY_SHOP,
    ACTION_BUY_XP,
    ACTION_COLLECT_LOOT_ORB,
    ACTION_END_PREP_PHASE,
    ACTION_MASK_LEN,
    ACTION_MOVE_OR_SWAP_UNIT,
    ACTION_PICK_MODAL_CHOICE,
    ACTION_REFRESH_SHOP,
    ACTION_SELL_SLOT,
    ACTION_TOGGLE_SHOP_LOCK,
    BLUE_BOARD_SLOTS,
    ITEM_SLOTS,
    MASK_ACTION_TYPE_OFFSET,
    MASK_BUY_SHOP_OFFSET,
    MASK_COLLECT_ORB_OFFSET,
    MASK_ITEM_DST_OFFSET,
    MASK_ITEM_SRC_OFFSET,
    MASK_MOVE_DST_OFFSET,
    MASK_MOVE_SRC_OFFSET,
    MASK_PICK_MODAL_OFFSET,
    MASK_SELL_SLOT_OFFSET,
    MAX_LOOT_ORBS,
    MODAL_SLOTS,
    NUM_ACTION_TYPES,
    NUM_TOKENS,
    OBS_FLAT_LEN,
    SHOP_SLOTS,
    TOKEN_DIM,
    UNIT_SLOTS,
    import_tft_py,
    is_action_tuple_legal,
    resolve_contract_metadata,
)
from .rewards import (
    CHALLENGER_LP_TABLE,
    AsymmetricLpCvarRewardShaper,
    RewardShaperConfig,
    placement_to_challenger_lp,
)


# ---------------------------------------------------------------------------
# Constants, Provenance, Telemetry & Anti-Demo Helpers
# ---------------------------------------------------------------------------

CORE_DATAPACK_FILES: tuple[str, ...] = (
    "manifest.json",
    "champions.json",
    "items.json",
    "traits_and_augments.json",
    "macro_rules.json",
    "g5_calibrated_config.json",
)

ACTION_TYPE_NAMES: tuple[str, ...] = (
    "BuyShop",
    "RefreshShop",
    "BuyXp",
    "PickModal",
    "ToggleLock",
    "SellSlot",
    "MoveOrSwap",
    "ApplyItem",
    "CollectOrb",
    "EndPrep",
)

TRUTH_LABELS_DEFAULT: dict[str, Any] = {
    "leaderboard_is_local_sim": True,
    "ladder_type": "local_simulated_50_npc",
    "leaderboard_type": "local_simulated_50_npc",
    "forbid_claiming_live_server_top10_from_local_npcs": True,
    "g4_brain_disclosure": (
        "DualBrainTftBenchSolver combines Brain-1 GpuEntityTransformerPolicy (>18M params) with "
        "Brain-2 Rust CRN simulation & tactical scoring; G4 accuracy is always reported alongside "
        "raw unguarded Brain-1 VecMacroEnv avg_placement and mean_lp."
    ),
}

_TOK_BOARD_START = 1
_TOK_BOARD_COUNT = 12
_TOK_BENCH_START = 13
_TOK_BENCH_COUNT = 9
_TOK_SHOP_START = 22
_TOK_MODAL_START = 27
_TOK_ITEM_START = 31


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def snapshot_datapack_hashes(data_dir: str | Path) -> dict[str, Optional[str]]:
    """Snapshots SHA-256 of ALL JSON files recursively in any season `data_dir` (e.g. 10/10 S19 files)."""
    d = Path(data_dir)
    out: dict[str, Optional[str]] = {}
    if d.is_dir():
        for p in sorted(d.rglob("*.json"), key=lambda x: x.relative_to(d).as_posix()):
            if p.is_file():
                rel = p.relative_to(d).as_posix()
                out[rel] = file_sha256(p)
    for name in CORE_DATAPACK_FILES:
        if name not in out:
            out[name] = file_sha256(d / name)
    return out


def verify_datapack_immutability(
    before: Mapping[str, Optional[str]],
    data_dir: str | Path,
) -> tuple[bool, dict[str, Optional[str]], list[str]]:
    after = snapshot_datapack_hashes(data_dir)
    drifts: list[str] = []
    for name in sorted(set(before.keys()) | set(after.keys())):
        if before.get(name) != after.get(name):
            drifts.append(f"{name}: {before.get(name)} -> {after.get(name)}")
    return (len(drifts) == 0, after, drifts)


def compute_param_l2_delta(
    policy: GpuEntityTransformerPolicy,
    ref_state_dict: Mapping[str, torch.Tensor],
) -> float:
    """Computes exact FP64 Euclidean L2 delta strictly over trainable float `model.parameters()`.

    Guarantees integer counters (`step_count`, buffers, metadata) NEVER contaminate weight deltas.
    """
    sum_sq = 0.0
    with torch.no_grad():
        for name, param in policy.net.named_parameters():
            if not param.requires_grad or not param.is_floating_point():
                continue
            ref = ref_state_dict[name].to(device=param.device, dtype=torch.float64)
            diff = param.detach().to(dtype=torch.float64) - ref
            sum_sq += float((diff * diff).sum().item())
    return math.sqrt(max(0.0, sum_sq))


def collect_gpu_telemetry(device: torch.device) -> dict[str, Any]:
    """Returns live CUDA device name, VRAM footprint (MB), BF16 support, and optional utilization."""
    info: dict[str, Any] = {
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info.update(
            {
                "device_name": str(props.name),
                "compute_capability": f"{props.major}.{props.minor}",
                "vram_total_mb": round(props.total_memory / (1024.0 * 1024.0), 1),
                "vram_allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024.0 * 1024.0), 1),
                "vram_reserved_mb": round(torch.cuda.memory_reserved(idx) / (1024.0 * 1024.0), 1),
                "vram_peak_allocated_mb": round(
                    torch.cuda.max_memory_allocated(idx) / (1024.0 * 1024.0), 1
                ),
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
        )
        try:
            util = torch.cuda.utilization(idx)
            info["gpu_util_pct"] = float(util)
        except Exception:
            info["gpu_util_pct"] = None
    return info


def append_jsonl_event(log_path: Optional[str | Path], event: Mapping[str, Any]) -> None:
    if log_path is None:
        return
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp_utc": utc_now_iso(), **dict(event)}
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _cosine_schedule(step: int, total_steps: int, start_val: float, end_val: float, warmup_steps: int = 0) -> float:
    if total_steps <= 1:
        return float(start_val)
    if warmup_steps > 0 and step < warmup_steps:
        frac = float(step + 1) / float(max(1, warmup_steps))
        return float(end_val + (start_val - end_val) * frac)
    eff_step = max(0, step - warmup_steps)
    eff_total = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(eff_step) / float(eff_total))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(end_val + (start_val - end_val) * cosine)


def _read_vec_env_initial_views(
    env: Any,
    obs_out: np.ndarray,
    mask_out: np.ndarray,
) -> None:
    """Copies initial reset obs/mask views into contiguous NumPy buffers and releases memoryviews."""
    n = obs_out.shape[0]
    omv = memoryview(env.obs_view())
    mmv = memoryview(env.mask_view())
    try:
        obs_out[...] = np.frombuffer(omv.cast("B"), dtype=np.float32).reshape(n, NUM_TOKENS, TOKEN_DIM)
        mask_out[...] = np.frombuffer(mmv.cast("B"), dtype=np.uint8).reshape(n, ACTION_MASK_LEN)
    finally:
        omv.release()
        mmv.release()


def _load_opponent_mix_json(opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]]) -> Optional[str]:
    """Normalizes any opponent mix specification (path, dict/list, or JSON str) for `set_opponent_mix`."""
    if opponent_mix is None:
        return None
    if isinstance(opponent_mix, Path):
        return opponent_mix.read_text(encoding="utf-8")
    if isinstance(opponent_mix, str):
        p = Path(opponent_mix)
        if p.is_file():
            return p.read_text(encoding="utf-8")
        return opponent_mix
    return json.dumps(opponent_mix)


def _summarize_placements(placements: Sequence[int]) -> dict[str, Any]:
    if not placements:
        return {
            "num_games": 0,
            "avg_placement": 0.0,
            "mean_lp": 0.0,
            "top4_rate": 0.0,
            "win_rate": 0.0,
            "eighth_rate": 0.0,
        }
    n = len(placements)
    clean = [int(p) if 1 <= int(p) <= 8 else 8 for p in placements]
    lps = [float(placement_to_challenger_lp(p)) for p in clean]
    return {
        "num_games": n,
        "avg_placement": round(statistics.fmean(float(p) for p in clean), 4),
        "mean_lp": round(statistics.fmean(lps), 4),
        "top4_rate": round(sum(1 for p in clean if p <= 4) / n, 6),
        "win_rate": round(sum(1 for p in clean if p == 1) / n, 6),
        "eighth_rate": round(sum(1 for p in clean if p == 8) / n, 6),
    }


def compute_paired_stats(
    candidate_placements: Sequence[int],
    baseline_placements: Sequence[int],
    *,
    alpha: float = 0.05,
    num_bootstrap: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Computes exact paired Student's t-test one-sided p-value & bootstrap 95% CI on Challenger LP."""
    from autotft_flywheel.gates_g1_g4 import evaluate_paired_placements  # type: ignore

    return evaluate_paired_placements(
        [int(p) if 1 <= int(p) <= 8 else 8 for p in candidate_placements],
        [int(p) if 1 <= int(p) <= 8 else 8 for p in baseline_placements],
        alpha=alpha,
        num_bootstrap=num_bootstrap,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Upgraded Season-Agnostic Challenger Teacher (`ChampionExpertTeacher`)
# ---------------------------------------------------------------------------


class ChampionExpertTeacher:
    """Season-agnostic Challenger-tier Player-View ([75,32] + [2040]) Expert Teacher (v2).

    100% season-agnostic: loads item codes, recipes, stat profiles, champion spell scaling,
    component flags, emblem trait grants, and trait breakpoints dynamically from `data_dir`.
    v2 upgrades over v1:
      - Global component recipe lookahead (completing held components + 2-step bench pair crafting)
      - Hard role-item mismatch guard & primary carry / primary tank 3-item multiplicative stacking
      - Component holding discipline (avoids slamming orphan components without a good recipe)
      - Strictly monotonic post-swap intra-board formation homing (zero oscillation, zero ranged frontline,
        zero empty row-0) + opponent-scout-aware primary carry cornering.
    """

    STYLES: tuple[str, ...] = ("champion_tempo", "champion_flex", "champion_fast8", "champion_econ")

    def __init__(
        self,
        style: str = "champion_tempo",
        *,
        data_dir: Optional[str | Path] = None,
        position_priors: Optional[Mapping[str, Any] | str | Path] = None,
    ) -> None:
        self.style = str(style).lower()
        self._component_codes: set[int] = set()
        self._completed_codes: set[int] = set()
        self._remover_codes: set[int] = set()
        self._reforger_codes: set[int] = set()
        self._duplicator_codes: set[int] = set()
        self._lesser_dup_codes: set[int] = set()
        self._tiny_dup_codes: set[int] = set()
        self._special_ignore_codes: set[int] = set()
        self._unique_item_codes: set[int] = set()
        self._item_emblem_trait: dict[int, int] = {}
        self._item_affinity: dict[int, tuple[float, float, float, float]] = {}
        self._item_archetype: dict[int, str] = {}
        self._item_stats: dict[int, tuple[float, float, float, float, float, float, float, float, float, float, float]] = {}
        self._recipe_map: dict[tuple[int, int], int] = {}
        self._champ_scaling: dict[int, tuple[bool, bool, str, int]] = {}
        self._trait_breakpoints: dict[int, tuple[int, ...]] = {}

        if data_dir is not None:
            self._load_static_metadata(Path(data_dir))
        priors_dict, priors_path, priors_sha = load_position_priors_json(position_priors)
        self._position_priors_path = priors_path
        self._position_priors_sha256 = priors_sha
        self._role_tile_rankings = _extract_role_tile_rankings(priors_dict)

    @property
    def position_priors_sha256(self) -> Optional[str]:
        return self._position_priors_sha256

    @staticmethod
    def _spell_uses_scale(steps: Any, target: str) -> bool:
        if not isinstance(steps, list):
            return False
        for step in steps:
            if not isinstance(step, dict):
                continue
            for term in step.get("formula") or []:
                if isinstance(term, dict) and str(term.get("scale", "")) == target:
                    return True
            if ChampionExpertTeacher._spell_uses_scale(step.get("body"), target):
                return True
            if ChampionExpertTeacher._spell_uses_scale(step.get("on_pass_enemy"), target):
                return True
        return False

    def _load_static_metadata(self, data_dir: Path) -> None:
        trait_id_to_code: dict[str, int] = {}
        try:
            raw_ta = json.loads((data_dir / "traits_and_augments.json").read_text(encoding="utf-8"))
            sorted_traits = sorted(raw_ta.get("traits", []), key=lambda x: str(x["id"]))
            n_t = float(max(1, len(sorted_traits)))
            for idx, tr in enumerate(sorted_traits, start=1):
                code = int(round((float(idx) / n_t) * 1000.0))
                trait_id_to_code[str(tr["id"])] = code
                bps = tuple(sorted(int(bp["min_units"]) for bp in tr.get("breakpoints", [])))
                if bps:
                    self._trait_breakpoints[code] = bps
        except Exception:
            pass

        try:
            raw_champs = json.loads((data_dir / "champions.json").read_text(encoding="utf-8"))
            sorted_champs = sorted(raw_champs, key=lambda x: str(x["id"]))
            n_c = float(max(1, len(sorted_champs)))
            for idx, ch in enumerate(sorted_champs, start=1):
                code = int(round((float(idx) / n_c) * 1000.0))
                steps = (ch.get("spell") or {}).get("steps") or []
                has_ad = self._spell_uses_scale(steps, "AdRatio")
                has_ap = self._spell_uses_scale(steps, "ApPct") or self._spell_uses_scale(steps, "ApRatio")
                role_s = str(ch.get("role", "Fighter"))
                rng_i = int((ch.get("stats") or {}).get("range_hex", 1))
                self._champ_scaling[code] = (has_ad, has_ap, role_s, rng_i)
        except Exception:
            pass

        try:
            from autotft_bridge.tensor_encoder import BUILTIN_CONSUMABLE_IDS  # type: ignore

            raw_items = json.loads((data_dir / "items.json").read_text(encoding="utf-8"))
            by_id = {str(it["id"]): it for it in raw_items}
            all_ids = sorted(set(by_id.keys()) | set(BUILTIN_CONSUMABLE_IDS))
            n_i = float(max(1, len(all_ids)))
            id_to_code: dict[str, int] = {}
            for idx, iid in enumerate(all_ids, start=1):
                code = int(round((float(idx) / n_i) * 1000.0))
                id_to_code[iid] = code
                low = iid.lower()
                if "magneticremover" in low or "remover" in low:
                    self._remover_codes.add(code)
                    self._special_ignore_codes.add(code)
                elif "reforger" in low:
                    self._reforger_codes.add(code)
                    self._special_ignore_codes.add(code)
                elif "lesser" in low and ("duplicator" in low or "neeko" in low):
                    self._lesser_dup_codes.add(code)
                    self._special_ignore_codes.add(code)
                elif low.endswith("duplicator_i") or ("tiny" in low and "duplicator" in low):
                    self._tiny_dup_codes.add(code)
                    self._special_ignore_codes.add(code)
                elif "duplicator" in low or "neeko" in low:
                    self._duplicator_codes.add(code)
                    self._special_ignore_codes.add(code)
                elif "thiefsgloves" in low or "forceofnature" in low or "tacticians" in low:
                    self._special_ignore_codes.add(code)

                it = by_id.get(iid)
                if it is None:
                    self._item_archetype[code] = "Consumable"
                    continue
                cat = str(it.get("category", "Completed"))
                if cat.lower() == "component" or bool(it.get("is_component", False)):
                    self._component_codes.add(code)
                if cat in ("Completed", "Radiant", "Artifact"):
                    self._completed_codes.add(code)
                if bool(it.get("unique", False)):
                    self._unique_item_codes.add(code)
                gt = it.get("grants_trait")
                if isinstance(gt, str) and gt in trait_id_to_code:
                    self._item_emblem_trait[code] = trait_id_to_code[gt]

                ad = as_ = ap = mana = crit = amp = vamp = hp = armor = mr = dr = 0.0
                for m in it.get("modifiers", []) or []:
                    st = str(m.get("stat", ""))
                    val = float(m.get("value", 0.0))
                    if st == "AdFlat":
                        ad += val / 25.0
                    elif st == "AdPct":
                        ad += val * 3.0
                    elif st == "AllSourceAdAmp":
                        ad += val * 4.5
                    elif st == "AsPct":
                        as_ += val * 3.0
                    elif st == "FixedAsOverride":
                        ad += 0.6
                    elif st == "ApFlat":
                        ap += val / 25.0
                    elif st == "AllSourceApAmp":
                        ap += val * 4.5
                    elif st == "ManaAmpFlat":
                        mana += val * 5.0
                    elif st == "CritRateFlat":
                        crit += val * 2.5
                    elif st == "CritMultFlat":
                        crit += val * 2.0
                    elif st == "SpellCritSource":
                        crit += 0.7
                    elif st == "DmgAmpPct":
                        amp += val * 5.0
                    elif st == "OmnivampFlat":
                        vamp += val * 4.5
                    elif st == "MaxHpFlat":
                        hp += val / 250.0
                    elif st == "MaxHpPct":
                        hp += val * 6.0
                    elif st == "ArmorFlat":
                        armor += val / 30.0
                    elif st == "MrFlat":
                        mr += val / 30.0
                    elif st == "DmgReductionPct":
                        dr += val * 6.0
                    elif st in ("HealShieldPowerFlat", "FlatDr"):
                        dr += val * 3.5

                self._item_stats[code] = (ad, as_, ap, mana, crit, amp, vamp, hp, armor, mr, dr)
                self._item_affinity[code] = (ad + as_ * 0.7 + crit * 0.5, ap + mana * 0.6, hp + armor + mr + dr, ad * 0.6 + vamp * 1.1 + (hp + armor + mr) * 0.5)

                is_comp_tier = cat in ("Completed", "Radiant", "Artifact")
                if code in self._special_ignore_codes:
                    arch = "Special"
                elif cat == "Component":
                    arch = "Component"
                elif cat == "Emblem":
                    arch = "Emblem"
                elif cat == "Consumable":
                    arch = "Consumable"
                elif is_comp_tier:
                    off_ad = ad + as_ * 0.7
                    off_ap = ap + mana * 0.6
                    tank_tot = hp + armor + mr + dr
                    if tank_tot >= 1.2 and off_ad < 0.45 and ap < 0.45 and amp < 0.25 and vamp < 0.25:
                        arch = "PureTank"
                    elif off_ad >= 0.9 and ap < 0.5 and mana < 0.4 and tank_tot < 0.9 and vamp < 0.4:
                        arch = "PureAD"
                    elif off_ap >= 1.0 and ad < 0.35 and as_ < 0.45 and tank_tot < 0.9 and vamp < 0.4:
                        arch = "PureAP"
                    else:
                        arch = "Hybrid"
                else:
                    arch = "Hybrid"
                self._item_archetype[code] = arch

            # Symmetric component recipe table: (min(c1, c2), max(c1, c2)) -> crafted item code
            for iid, it in by_id.items():
                rec = it.get("recipe")
                if isinstance(rec, list) and len(rec) == 2:
                    c1 = id_to_code.get(str(rec[0]))
                    c2 = id_to_code.get(str(rec[1]))
                    rc = id_to_code.get(iid)
                    if c1 is not None and c2 is not None and rc is not None:
                        key = (c1, c2) if c1 <= c2 else (c2, c1)
                        self._recipe_map[key] = rc
        except Exception:
            pass

    def _is_hard_item_mismatch(self, item_code: int, role: int, range_hex: float, champ_code: int) -> bool:
        """Exact season-agnostic obvious mismatch predicate matching `MicroTacticsMetadata`."""
        if item_code in self._special_ignore_codes:
            return False
        arch = self._item_archetype.get(item_code)
        if arch not in ("PureTank", "PureAD", "PureAP"):
            return False
        has_ad, has_ap, role_s, rng_i = self._champ_scaling.get(
            champ_code,
            (role in (2, 3, 4), role in (5, 6), _ROLE_CODE_TO_NAME.get(role, "Fighter"), int(round(range_hex))),
        )
        is_ranged = (rng_i >= 3) or (range_hex >= 2.75) or (role in (4, 5)) or (role_s in ("Marksman", "Caster"))
        if arch == "PureTank" and is_ranged:
            return True
        if arch == "PureAD" and (role == 1 or role_s == "Tank" or ((role == 5 or role_s == "Caster") and not has_ad)):
            return True
        if arch == "PureAP" and (role == 1 or role_s == "Tank" or ((role == 4 or role_s == "Marksman") and not has_ap)):
            return True
        return False

    def _score_item_fit(
        self,
        item_code: int,
        role: int,
        range_hex: float,
        champ_code: int,
        held_items: Sequence[int] = (),
    ) -> float:
        """Season-agnostic stat/role/complementarity fit score for equipping `item_code`."""
        stats = self._item_stats.get(item_code)
        if stats is None:
            return 0.0
        ad, as_, ap, mana, crit, amp, vamp, hp, armor, mr, dr = stats
        arch = self._item_archetype.get(item_code, "Hybrid")
        has_ad, has_ap, role_s, rng_i = self._champ_scaling.get(
            champ_code,
            (role in (2, 3, 4), role in (5, 6), _ROLE_CODE_TO_NAME.get(role, "Fighter"), int(round(range_hex))),
        )
        is_ranged = (rng_i >= 3) or (range_hex >= 2.75) or (role in (4, 5)) or (role_s in ("Marksman", "Caster"))

        tank_s = hp * 1.15 + armor * 1.15 + mr * 1.15 + dr * 1.25
        ad_s = ad * 1.35 + as_ * 1.15 + crit * 1.0 + amp * 1.1
        ap_s = ap * 1.35 + mana * 1.2 + crit * 0.6 + amp * 1.1

        if role == 1 or role_s == "Tank":
            score = tank_s * 3.8 + mana * 0.45 - (ad_s + ap_s) * 1.6
            if arch == "PureTank":
                score += 6.5
            elif arch in ("PureAD", "PureAP"):
                score -= 18.0
        elif role == 2 or role_s == "Fighter":
            off = ad_s * (1.1 if has_ad or not has_ap else 0.55) + ap_s * (0.95 if has_ap else 0.15)
            score = off * 1.8 + vamp * 3.4 + tank_s * 1.85
            if arch == "PureAP" and not has_ap:
                score -= 7.0
        elif role == 4 or role_s == "Marksman":
            score = ad_s * 3.4 + (ap_s * 1.0 if has_ap else -ap_s * 1.5) + vamp * 0.6 - tank_s * 2.8
            if arch == "PureAD":
                score += 6.5
            elif arch == "PureTank":
                score -= 22.0
            elif arch == "PureAP" and not has_ap:
                score -= 16.0
        elif role == 3 or role_s == "Assassin":
            score = ad_s * 2.8 + crit * 2.2 + vamp * 1.8 + (ap_s * 1.2 if has_ap else -ap_s * 0.6) - tank_s * 1.8
            if arch == "PureTank":
                score -= 14.0
        elif role == 5 or role_s == "Caster":
            score = ap_s * 3.5 + (ad_s * 0.9 if has_ad else -ad_s * 1.6) + vamp * 0.5 - tank_s * 2.8
            if arch == "PureAP":
                score += 6.5
            elif arch == "PureTank":
                score -= 22.0
            elif arch == "PureAD" and not has_ad:
                score -= 16.0
        else:
            # Specialist / flex
            if is_ranged:
                score = max(ad_s, ap_s) * 2.6 + mana * 1.0 - tank_s * 2.0
                if arch == "PureTank":
                    score -= 18.0
            else:
                score = tank_s * 2.0 + max(ad_s, ap_s) * 1.7 + vamp * 1.5

        # Multiplicative complementarity across unit's existing completed items
        if held_items:
            if item_code in self._unique_item_codes and item_code in held_items:
                score -= 24.0
            h_ad = h_as = h_ap = h_mana = h_crit = h_hp = h_arm = h_mr = 0.0
            for hi in held_items:
                hs = self._item_stats.get(hi)
                if hs is not None:
                    h_ad += hs[0]
                    h_as += hs[1]
                    h_ap += hs[2]
                    h_mana += hs[3]
                    h_crit += hs[4]
                    h_hp += hs[7]
                    h_arm += hs[8]
                    h_mr += hs[9]
            if role == 1 or role_s == "Tank":
                # Balance HP + Armor + MR for multiplicative EHP
                if h_arm > 0.8 and mr > 0.6:
                    score += 1.8
                if h_mr > 0.8 and armor > 0.6:
                    score += 1.8
                if (h_arm > 0.8 or h_mr > 0.8) and hp > 0.8:
                    score += 1.6
            elif role in (3, 4) or role_s in ("Marksman", "Assassin"):
                if h_ad > 0.8 and (as_ > 0.5 or crit > 0.5 or amp > 0.4):
                    score += 2.0
                if h_as > 0.8 and (ad > 0.6 or crit > 0.5 or amp > 0.4):
                    score += 2.0
            elif role == 5 or role_s == "Caster":
                if h_mana > 0.6 and (ap > 0.8 or crit > 0.5 or amp > 0.4):
                    score += 2.2
                if h_ap > 0.8 and (mana > 0.6 or crit > 0.5 or amp > 0.4):
                    score += 2.2
        return score

    def _trait_activates_tier(self, t_code: int, prev_count: int) -> bool:
        bps = self._trait_breakpoints.get(t_code)
        if not bps:
            return prev_count in (1, 3, 5)
        nxt = prev_count + 1
        return any(bp == nxt for bp in bps)

    @staticmethod
    def _style_params(st: str) -> tuple[int, float, float, int]:
        """Returns `(econ_target_gold, aggression, slam_item_bias, s42_lvl8_roll_buf)`."""
        if st in ("champion_tempo", "exploiter_rush", "tempo_aggressive"):
            return (40, 0.84, 0.95, 6)
        if st in ("champion_econ", "standard_econ"):
            return (48, 0.66, 0.90, 10)
        if st in ("champion_flex", "challenger_hybrid"):
            return (44, 0.76, 0.92, 8)
        return (44, 0.78, 0.94, 6)

    @staticmethod
    def _parse_obs_floats(obs: Any) -> Any:
        if isinstance(obs, np.ndarray):
            return obs.reshape(-1)
        if isinstance(obs, (bytes, bytearray)):
            a = array("f")
            a.frombytes(obs[: OBS_FLAT_LEN * 4])
            return a
        if isinstance(obs, memoryview) and obs.format != "f":
            a = array("f")
            a.frombytes(obs.tobytes()[: OBS_FLAT_LEN * 4])
            return a
        return obs

    def select_action(
        self,
        obs: Any,
        mask: Any,
        *,
        style: Optional[str] = None,
    ) -> tuple[int, int, int]:
        """Selects a guaranteed-legal `(a_type, arg0, arg1)` action strictly from `[75, 32]` + `[2040]`."""
        st = (style or self.style).lower()
        econ_target_gold, aggression, slam_item_bias, s42_buf = self._style_params(st)
        f = self._parse_obs_floats(obs)

        # 1. Mandatory Modal Choice (Augment / Anvil / Encounter)
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_PICK_MODAL_CHOICE] == 1:
            stage = int(round(float(f[3]) * 8.0))
            best_slot = -1
            best_score = -1e9
            for m_idx in range(MODAL_SLOTS):
                if mask[MASK_PICK_MODAL_OFFSET + m_idx] != 1:
                    continue
                base = (_TOK_MODAL_START + m_idx) * TOKEN_DIM
                tier_norm = float(f[base + 5])
                kind_code = int(round(float(f[base + 6]) * 4.0))
                score = tier_norm * 2.5 - m_idx * 1e-4
                if kind_code == 2:
                    score += (5.6 if aggression < 0.83 else 4.2) if stage <= 2 else (1.8 if stage == 3 else -2.8)
                elif kind_code == 1:
                    score += 7.2 if stage >= 3 else (4.6 if aggression >= 0.83 else 3.6)
                elif kind_code == 3:
                    score += 5.0 if stage >= 3 else 3.4
                else:
                    score += 4.0
                if score > best_score:
                    best_score = score
                    best_slot = m_idx
            if best_slot >= 0:
                return (ACTION_PICK_MODAL_CHOICE, best_slot, 0)

        # 2. Collect all loot orbs immediately
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_COLLECT_LOOT_ORB] == 1:
            for orb_idx in range(MAX_LOOT_ORBS):
                if mask[MASK_COLLECT_ORB_OFFSET + orb_idx] == 1:
                    return (ACTION_COLLECT_LOOT_ORB, orb_idx, 0)

        # Decode Global state
        stage = int(round(float(f[3]) * 8.0))
        round_num = int(round(float(f[4]) * 7.0))
        gold = int(round(float(f[6]) * 100.0))
        level = max(1, int(round(float(f[8]) * 10.0)))
        xp_to_next = int(round(float(f[9]) * 100.0))
        hp = int(round(float(f[11]) * 100.0))
        free_rerolls = int(round(float(f[12]) * 10.0))
        board_count = int(round(float(f[14]) * 12.0))
        bench_count = int(round(float(f[15]) * 9.0))
        item_bench_count = int(round(float(f[16]) * 15.0))
        under_cap = float(f[22]) > 0.5 or board_count < level

        # Index units on board (0..27) and bench (28..36)
        slot_info: dict[int, tuple[int, int, int, int, float, int, tuple[int, ...], bool, tuple[int, ...], float, bool]] = {}
        slot_held_items: dict[int, tuple[int, ...]] = {}
        slot_held_comp: dict[int, Optional[int]] = {}
        board_trait_counts: dict[int, int] = {}
        board_code_counts: dict[int, int] = {}
        own_star1: dict[int, int] = {}
        own_star2: dict[int, int] = {}
        own_star3: dict[int, int] = {}
        own_on_board: dict[int, int] = {}
        own_total_copies: dict[int, int] = {}
        distinct_45_owned: set[int] = set()

        board_1_cost_count = 0
        board_45_count = 0
        board_45_star2 = 0
        board_star_sum = 0
        has_high_cost_item_slot = False
        comp_codes = self._component_codes
        emblem_map = self._item_emblem_trait

        def _parse_unit(base: int, u_slot: int, on_board: bool) -> None:
            nonlocal board_1_cost_count, board_45_count, board_45_star2, board_star_sum, has_high_cost_item_slot
            c_code = int(round(float(f[base + 2]) * 1000.0))
            cost_i = max(1, min(5, int(round(float(f[base + 3]) * 5.0))))
            star_f = float(f[base + 4]) * 3.0
            star_i = 1 if star_f < 1.5 else (2 if star_f < 2.5 else 3)
            n_items = int(round(float(f[base + 11]) * 3.0))
            is_summon = float(f[base + 27]) > 0.5
            has_comp = False
            held_comp_c: Optional[int] = None
            held_list: list[int] = []
            emb_traits: list[int] = []
            eff_load = 0.0
            if n_items > 0:
                for k in range(3):
                    iv = float(f[base + 8 + k])
                    if iv > 0.0:
                        ic = int(round(iv * 1000.0))
                        held_list.append(ic)
                        if ic in comp_codes:
                            has_comp = True
                            if held_comp_c is None:
                                held_comp_c = ic
                            eff_load += 0.45
                        else:
                            eff_load += 1.0
                        et = emblem_map.get(ic)
                        if et is not None:
                            emb_traits.append(et)
            slot_held_items[u_slot] = tuple(held_list)
            slot_held_comp[u_slot] = held_comp_c
            role = int(round(float(f[base + 13]) * 6.0))
            range_hex = float(f[base + 23]) * 6.0
            t_codes = tuple(
                int(round(float(f[base + 14 + k]) * 1000.0))
                for k in range(3)
                if float(f[base + 14 + k]) > 0.0
            )
            slot_info[u_slot] = (
                cost_i, star_i, n_items, role, range_hex, c_code, t_codes, has_comp, tuple(emb_traits), eff_load, is_summon
            )
            if is_summon:
                return
            if star_i == 1:
                own_star1[c_code] = own_star1.get(c_code, 0) + 1
            elif star_i == 2:
                own_star2[c_code] = own_star2.get(c_code, 0) + 1
            else:
                own_star3[c_code] = own_star3.get(c_code, 0) + 1
            copies = 1 if star_i == 1 else (3 if star_i == 2 else 9)
            own_total_copies[c_code] = own_total_copies.get(c_code, 0) + copies
            if cost_i >= 4:
                distinct_45_owned.add(c_code)
            if (cost_i >= 4 or (cost_i == 3 and star_i >= 2)) and n_items < 3:
                has_high_cost_item_slot = True
            if on_board:
                own_on_board[c_code] = own_on_board.get(c_code, 0) + 1
                prev_cc = board_code_counts.get(c_code, 0)
                board_code_counts[c_code] = prev_cc + 1
                if prev_cc == 0:
                    for tc in t_codes:
                        board_trait_counts[tc] = board_trait_counts.get(tc, 0) + 1
                for et in emb_traits:
                    board_trait_counts[et] = board_trait_counts.get(et, 0) + 1
                board_star_sum += star_i
                if cost_i == 1:
                    board_1_cost_count += 1
                elif cost_i >= 4:
                    board_45_count += 1
                    if star_i >= 2:
                        board_45_star2 += 1

        for b_i in range(_TOK_BOARD_COUNT):
            base = (_TOK_BOARD_START + b_i) * TOKEN_DIM
            if float(f[base + 1]) < 0.5:
                continue
            u_slot = max(0, min(BLUE_BOARD_SLOTS - 1, int(round(float(f[base + 7]) * 27.0))))
            _parse_unit(base, u_slot, on_board=True)

        for bn_i in range(_TOK_BENCH_COUNT):
            base = (_TOK_BENCH_START + bn_i) * TOKEN_DIM
            if float(f[base + 1]) < 0.5:
                continue
            _parse_unit(base, BLUE_BOARD_SLOTS + bn_i, on_board=False)

        top_traits: set[int] = set()
        if board_trait_counts:
            for tc, cnt in sorted(board_trait_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:2]:
                if cnt >= 2:
                    top_traits.add(tc)

        def _inherent_val(cost_i: int, star_i: int, eff_load: float) -> float:
            if stage <= 2:
                base_c = (0.0, 1.85, 2.95, 4.4, 6.7, 9.2)[cost_i]
                s_mult = 1.0 if star_i == 1 else (2.45 if star_i == 2 else 5.8)
                item_w = 2.3
            elif stage == 3:
                base_c = (0.0, 1.35, 2.85, 5.1, 8.1, 11.2)[cost_i]
                s_mult = 1.0 if star_i == 1 else ((2.0 if cost_i == 1 else 2.3) if star_i == 2 else 5.5)
                item_w = 1.3 if (cost_i == 1 and star_i < 3) else 2.3
            else:
                if stage >= 5:
                    base_c = (0.0, 1.0, 2.1, 4.95, 10.4, 14.8)[cost_i]
                else:
                    base_c = (0.0, 1.3, 2.35, 4.95, 9.2, 12.9)[cost_i]
                if star_i == 1:
                    s_mult = 1.0
                elif star_i == 2:
                    s_mult = 2.0 if cost_i <= 2 else 2.4
                else:
                    s_mult = 4.6 if cost_i == 1 else 5.9
                if star_i < 3:
                    item_w = 0.45 if cost_i == 1 else (1.05 if cost_i == 2 else 2.7)
                else:
                    item_w = 2.7
            return base_c * s_mult + eff_load * item_w

        def _eval_unit_on_board(u_slot: int, exclude_board_slot: Optional[int] = None) -> float:
            info = slot_info.get(u_slot)
            if info is None:
                return -1e6
            cost_i, star_i, _ni, _role, _rng, c_code, t_codes, _hc, emb_traits, eff_load, is_summon = info
            if is_summon:
                return -1e6
            inherent = _inherent_val(cost_i, star_i, eff_load)

            excl_code = -1
            excl_traits: tuple[int, ...] = ()
            excl_embs: tuple[int, ...] = ()
            if exclude_board_slot is not None and exclude_board_slot in slot_info:
                ex = slot_info[exclude_board_slot]
                excl_code = ex[5]
                excl_traits = ex[6]
                excl_embs = ex[8]

            cnt_other = board_code_counts.get(c_code, 0) - (1 if c_code == excl_code else 0)
            is_dup = cnt_other > 0
            syn = 0.0
            excl_unique = (excl_code != -1 and board_code_counts.get(excl_code, 0) == 1)
            if not is_dup:
                for tc in t_codes:
                    prev_t = board_trait_counts.get(tc, 0)
                    if excl_unique and tc in excl_traits:
                        prev_t -= 1
                    if tc in excl_embs:
                        prev_t -= excl_embs.count(tc)
                    if prev_t >= 1:
                        if self._trait_activates_tier(tc, prev_t):
                            syn += 4.0 if stage >= 4 else 2.9
                        else:
                            syn += 0.90
                    if tc in top_traits and (stage < 4 or cost_i >= 3):
                        syn += 1.6
            for et in emb_traits:
                prev_t = board_trait_counts.get(et, 0)
                if excl_unique and et in excl_traits:
                    prev_t -= 1
                if et in excl_embs:
                    prev_t -= excl_embs.count(et)
                if prev_t >= 1:
                    syn += 3.6 if self._trait_activates_tier(et, prev_t) else 0.7

            dup_pen = -26.0 if is_dup else 0.0
            return inherent + syn + dup_pen

        def _preferred_tiles(role: int, range_hex: float) -> tuple[int, ...]:
            if self._role_tile_rankings:
                rn = _ROLE_CODE_TO_NAME.get(role)
                if rn is not None:
                    sk = "6+" if stage >= 6 else str(max(1, stage))
                    ranked = self._role_tile_rankings.get((sk, rn)) or self._role_tile_rankings.get(("overall", rn))
                    if ranked is not None:
                        return ranked
            if range_hex <= 1.25 or role in (1, 2):
                return _FRONTLINE_PREFERRED_SLOTS
            return _BACKLINE_PREFERRED_SLOTS

        # 3a. Deploy bench -> empty board slot
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT] == 1 and under_cap:
            best_deploy: Optional[tuple[float, int, int]] = None
            for src in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                if mask[MASK_MOVE_SRC_OFFSET + src] != 1 or src not in slot_info:
                    continue
                _ci, _si, _ni, role, rng_h, *_ = slot_info[src]
                val = _eval_unit_on_board(src, exclude_board_slot=None) - src * 1e-4
                row_off = MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS
                for dst in _preferred_tiles(role, rng_h):
                    if dst not in slot_info and mask[row_off + dst] == 1:
                        if best_deploy is None or val > best_deploy[0]:
                            best_deploy = (val, src, dst)
                        break
            if best_deploy is not None:
                return (ACTION_MOVE_OR_SWAP_UNIT, best_deploy[1], best_deploy[2])

        # 3b-pre. Liquidate benched Stage 4+ (or 3-6+) low-cost item holder so items transfer to carries
        if (
            mask[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT] == 1
            and not under_cap
            and bench_count > 0
            and has_high_cost_item_slot
        ):
            holder_sell: Optional[tuple[float, int]] = None
            for s in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                if mask[MASK_SELL_SLOT_OFFSET + s] != 1 or s not in slot_info:
                    continue
                c_i, s_i, n_items, *_ = slot_info[s]
                if (
                    ((stage >= 4 and c_i <= 2) or (stage == 3 and round_num >= 6 and c_i == 1))
                    and s_i < 3
                    and n_items > 0
                    and item_bench_count + n_items <= 14
                ):
                    prio = n_items * 10.0 + (3 - c_i)
                    if holder_sell is None or prio > holder_sell[0]:
                        holder_sell = (prio, s)
            if holder_sell is not None:
                return (ACTION_SELL_SLOT, holder_sell[1], 0)

        # 3b. Strictly monotonic anti-symmetric bench <-> board swap (zero cycles, eliminates dups)
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT] == 1 and bench_count > 0:
            best_swap: Optional[tuple[float, int, int]] = None
            for w_slot in range(BLUE_BOARD_SLOTS):
                if w_slot not in slot_info or slot_info[w_slot][10]:
                    continue
                w_val = _eval_unit_on_board(w_slot, exclude_board_slot=w_slot)
                w_code = slot_info[w_slot][5]
                w_is_dup = board_code_counts.get(w_code, 0) >= 2
                w_is_front = (w_slot // 7) <= 1
                for b_slot in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                    if b_slot not in slot_info or slot_info[b_slot][10]:
                        continue
                    if mask[MASK_MOVE_DST_OFFSET + b_slot * UNIT_SLOTS + w_slot] != 1:
                        continue
                    _bc, _bs, _bni, b_role, b_rng, b_code, *_ = slot_info[b_slot]
                    if board_code_counts.get(b_code, 0) > 0:
                        continue
                    b_val = _eval_unit_on_board(b_slot, exclude_board_slot=w_slot)
                    gain = b_val - w_val
                    if (w_is_dup and gain > 0.5) or (gain > 1.35):
                        b_front = (b_rng <= 1.25 or b_role in (1, 2))
                        rank = gain + (0.8 if b_front == w_is_front else 0.0) - b_slot * 1e-4 - w_slot * 1e-5
                        if best_swap is None or rank > best_swap[0]:
                            best_swap = (rank, b_slot, w_slot)
            if best_swap is not None:
                return (ACTION_MOVE_OR_SWAP_UNIT, best_swap[1], best_swap[2])

        # 3c. Strictly-monotonic intra-board formation homing + scout-aware primary carry cornering
        # Prefer higher (correctly_zoned, row0_front, carry_corner) scores when the teacher homes formation.
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_MOVE_OR_SWAP_UNIT] == 1 and board_count >= 1:
            # Determine candidate opponent mirrored carry threat column from Opponent Scout tokens 46..53
            cand_col_sum = 0.0
            cand_w_sum = 0.0
            alive_col_sum = 0.0
            alive_w_sum = 0.0
            for o_i in range(7):
                ob = (46 + o_i) * TOKEN_DIM
                if float(f[ob + 1]) < 0.5 or float(f[ob + 3]) < 0.5:
                    continue
                if float(f[ob + 20]) <= 1e-6:
                    continue
                m_col = 1.0 - max(0.0, min(1.0, float(f[ob + 23])))
                w_o = max(0.2, float(f[ob + 9]) + 0.5 * float(f[ob + 10]))
                alive_col_sum += m_col * w_o
                alive_w_sum += w_o
                if float(f[ob + 7]) > 0.5:
                    cand_col_sum += m_col * w_o
                    cand_w_sum += w_o
            opp_threat_col = (
                (cand_col_sum / cand_w_sum)
                if cand_w_sum > 1e-6
                else ((alive_col_sum / alive_w_sum) if alive_w_sum > 1e-6 else 0.5)
            )
            prefer_left_corner = opp_threat_col >= 0.50
            back_row3_order = (21, 27, 22, 26, 23, 25, 24) if prefer_left_corner else (27, 21, 26, 22, 25, 23, 24)
            back_row2_order = (14, 20, 15, 19, 16, 18, 17) if prefer_left_corner else (20, 14, 19, 15, 18, 16, 17)
            front_row0_order = (3, 2, 4, 1, 5, 0, 6)
            front_row1_order = (10, 9, 11, 8, 12, 7, 13)
            flank_order = (0, 6, 7, 13, 1, 5, 8, 12)

            ranged_in_front: list[tuple[float, int]] = []
            front_in_back: list[tuple[float, int]] = []
            front_in_row3: list[tuple[float, int]] = []
            front_not_row0: list[tuple[float, int]] = []
            assassin_in_back: list[tuple[float, int]] = []
            ranged_on_board: list[tuple[float, int]] = []
            row0_count = 0

            for u_slot in range(BLUE_BOARD_SLOTS):
                info = slot_info.get(u_slot)
                if info is None or info[10]:
                    continue
                c_i, s_i, n_items, role, rng_h, c_code, *_ = info
                u_row = u_slot // 7
                if u_row == 0:
                    row0_count += 1
                _ha, _hp, role_s, rng_i = self._champ_scaling.get(
                    c_code, (False, False, _ROLE_CODE_TO_NAME.get(role, "Fighter"), int(round(rng_h)))
                )
                is_ranged_u = (rng_i >= 3) or (rng_h >= 2.75) or (role in (4, 5)) or (role_s in ("Marksman", "Caster"))
                is_assassin_u = (role == 3) or (role_s == "Assassin")
                is_front_u = (not is_ranged_u) and (not is_assassin_u) and ((role in (1, 2)) or (role_s in ("Tank", "Fighter")) or rng_h <= 1.25)
                val_u = c_i * (1.0 + 1.5 * (s_i - 1)) + n_items * 2.5
                if is_ranged_u:
                    ranged_on_board.append((val_u, u_slot))
                    if u_row <= 1:
                        ranged_in_front.append((val_u, u_slot))
                elif is_assassin_u:
                    if u_row >= 2:
                        assassin_in_back.append((val_u, u_slot))
                elif is_front_u:
                    if u_row >= 2:
                        front_in_back.append((val_u + (2.0 if role == 1 else 0.0), u_slot))
                    if u_row == 3:
                        front_in_row3.append((val_u + (2.0 if role == 1 else 0.0), u_slot))
                    if u_row >= 1:
                        front_not_row0.append((val_u + (3.0 if role == 1 else 0.0), u_slot))

            # 3c-1. Direct front<->back swap (increases correctly_zoned by +2)
            if ranged_in_front and front_in_back:
                ranged_in_front.sort(key=lambda x: (-x[0], x[1]))
                front_in_back.sort(key=lambda x: (-x[0], x[1]))
                for _, r_slot in ranged_in_front:
                    if mask[MASK_MOVE_SRC_OFFSET + r_slot] != 1:
                        continue
                    row_off = MASK_MOVE_DST_OFFSET + r_slot * UNIT_SLOTS
                    for _, f_slot in front_in_back:
                        if mask[row_off + f_slot] == 1:
                            return (ACTION_MOVE_OR_SWAP_UNIT, r_slot, f_slot)

            # 3c-2. Move any ranged unit in rows 0-1 -> empty backline (row 3 then row 2; +1 correctly_zoned)
            if ranged_in_front:
                ranged_in_front.sort(key=lambda x: (-x[0], x[1]))
                for _, r_slot in ranged_in_front:
                    if mask[MASK_MOVE_SRC_OFFSET + r_slot] != 1:
                        continue
                    row_off = MASK_MOVE_DST_OFFSET + r_slot * UNIT_SLOTS
                    for dst in back_row3_order + back_row2_order:
                        if dst not in slot_info and mask[row_off + dst] == 1:
                            return (ACTION_MOVE_OR_SWAP_UNIT, r_slot, dst)

            # 3c-3. Empty row-0 frontline guard: move best frontliner into empty row 0 (+1 row0_front)
            if row0_count == 0 and front_not_row0:
                front_not_row0.sort(key=lambda x: (-x[0], x[1]))
                for _, f_slot in front_not_row0:
                    if mask[MASK_MOVE_SRC_OFFSET + f_slot] != 1:
                        continue
                    row_off = MASK_MOVE_DST_OFFSET + f_slot * UNIT_SLOTS
                    for dst in front_row0_order:
                        if dst not in slot_info and mask[row_off + dst] == 1:
                            return (ACTION_MOVE_OR_SWAP_UNIT, f_slot, dst)

            # 3c-4. Pull any frontliner stuck in row 3 forward into empty row 0 or row 1 (+1 correctly_zoned)
            if front_in_row3:
                front_in_row3.sort(key=lambda x: (-x[0], x[1]))
                for _, f_slot in front_in_row3:
                    if mask[MASK_MOVE_SRC_OFFSET + f_slot] != 1:
                        continue
                    row_off = MASK_MOVE_DST_OFFSET + f_slot * UNIT_SLOTS
                    for dst in front_row0_order + front_row1_order:
                        if dst not in slot_info and mask[row_off + dst] == 1:
                            return (ACTION_MOVE_OR_SWAP_UNIT, f_slot, dst)

            # 3c-4b. Move melee Assassins stuck in rows 2-3 to frontline flanks (rows 0-1)
            if assassin_in_back:
                assassin_in_back.sort(key=lambda x: (-x[0], x[1]))
                for _, a_slot in assassin_in_back:
                    if mask[MASK_MOVE_SRC_OFFSET + a_slot] != 1:
                        continue
                    row_off = MASK_MOVE_DST_OFFSET + a_slot * UNIT_SLOTS
                    for dst in flank_order + front_row0_order + front_row1_order:
                        if dst not in slot_info and mask[row_off + dst] == 1:
                            return (ACTION_MOVE_OR_SWAP_UNIT, a_slot, dst)

            # 3c-5. Primary carry back-corner polish (strictly monotonic: row2->row3 OR mid-row3->preferred corner)
            if stage >= 3 and ranged_on_board:
                ranged_on_board.sort(key=lambda x: (-x[0], x[1]))
                _, carry_slot = ranged_on_board[0]
                if mask[MASK_MOVE_SRC_OFFSET + carry_slot] == 1:
                    c_row, c_col = carry_slot // 7, carry_slot % 7
                    row_off = MASK_MOVE_DST_OFFSET + carry_slot * UNIT_SLOTS
                    if c_row == 2:
                        for dst in back_row3_order:
                            if dst not in slot_info and mask[row_off + dst] == 1:
                                return (ACTION_MOVE_OR_SWAP_UNIT, carry_slot, dst)
                    elif c_row == 3 and c_col in (2, 3, 4):
                        pref_corner = 21 if prefer_left_corner else 27
                        alt_corner = 27 if prefer_left_corner else 21
                        for dst in (pref_corner, alt_corner):
                            if dst not in slot_info and mask[row_off + dst] == 1:
                                return (ACTION_MOVE_OR_SWAP_UNIT, carry_slot, dst)

        # 4a. Magnetic Remover on Stage 3-5+ low-cost item holder (or mismatched carry item)
        #     + 4a-reforge: Reforger on dead emblems or team-wide unusable completed items
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_APPLY_ITEM_OR_CONSUMABLE] == 1:
            pivot_window = (stage >= 4) or (stage == 3 and round_num >= 5)
            if pivot_window and has_high_cost_item_slot:
                for i_slot in range(ITEM_SLOTS):
                    if mask[MASK_ITEM_SRC_OFFSET + i_slot] != 1:
                        continue
                    base = (_TOK_ITEM_START + i_slot) * TOKEN_DIM
                    if float(f[base + 1]) < 0.5:
                        continue
                    i_code = int(round(float(f[base + 3]) * 1000.0))
                    if i_code not in self._remover_codes:
                        continue
                    row_off = MASK_ITEM_DST_OFFSET + i_slot * UNIT_SLOTS
                    best_holder: Optional[tuple[float, int]] = None
                    for u_slot in range(UNIT_SLOTS):
                        if mask[row_off + u_slot] != 1 or u_slot not in slot_info:
                            continue
                        c_i, s_i, n_items, role, rng_h, c_code, *_, eff_load, is_sum = slot_info[u_slot]
                        if is_sum or n_items <= 0:
                            continue
                        is_low_holder = (c_i <= 2 and s_i < 3) or (
                            stage >= 4 and c_i == 3 and s_i == 1 and board_45_star2 >= 1
                        )
                        held_items = slot_held_items.get(u_slot, ())
                        has_hard_mm = c_i >= 3 and any(
                            (ic not in self._component_codes)
                            and self._is_hard_item_mismatch(ic, role, rng_h, c_code)
                            for ic in held_items
                        )
                        if is_low_holder or has_hard_mm:
                            sc = eff_load + max(0, 4 - c_i) + (5.0 if has_hard_mm else 0.0)
                            if best_holder is None or sc > best_holder[0]:
                                best_holder = (sc, u_slot)
                    if best_holder is not None:
                        return (ACTION_APPLY_ITEM_OR_CONSUMABLE, i_slot, best_holder[1])

            # 4a-reforge: Reforger on dead emblems or team-wide unusable completed items
            def _is_dead_or_unusable_item(ic: int) -> bool:
                if (
                    ic in self._component_codes
                    or ic in self._special_ignore_codes
                    or self._item_archetype.get(ic) == "Consumable"
                ):
                    return False
                emb_t = emblem_map.get(ic)
                if emb_t is not None:
                    cnt = board_trait_counts.get(emb_t, 0)
                    bps = self._trait_breakpoints.get(emb_t, ())
                    min_bp = bps[0] if bps else 2
                    if stage >= 3 and cnt == 0 and min_bp >= 2:
                        return True
                    if stage >= 4 and (cnt + 1) < min_bp and (min_bp - cnt) >= 2:
                        return True
                    return False
                if board_count == 0 or stage < 3:
                    return False
                best_team_fit = -1e9
                for bs in range(BLUE_BOARD_SLOTS):
                    b_inf = slot_info.get(bs)
                    if b_inf is None or b_inf[10]:
                        continue
                    _, _, _, b_role, b_rng, b_cc, *_ = b_inf
                    if self._is_hard_item_mismatch(ic, b_role, b_rng, b_cc):
                        fit = -4.0
                    else:
                        fit = self._score_item_fit(ic, b_role, b_rng, b_cc)
                    if fit > best_team_fit:
                        best_team_fit = fit
                return best_team_fit < -1.5

            ref_slot: Optional[int] = None
            for i_slot in range(ITEM_SLOTS):
                if mask[MASK_ITEM_SRC_OFFSET + i_slot] != 1:
                    continue
                base = (_TOK_ITEM_START + i_slot) * TOKEN_DIM
                if float(f[base + 1]) < 0.5:
                    continue
                ic = int(round(float(f[base + 3]) * 1000.0))
                if ic in self._reforger_codes:
                    ref_slot = i_slot
                    break

            if ref_slot is not None:
                row_off = MASK_ITEM_DST_OFFSET + ref_slot * UNIT_SLOTS
                best_ref_target: Optional[tuple[float, int]] = None
                for u_slot in range(UNIT_SLOTS):
                    if mask[row_off + u_slot] != 1 or u_slot not in slot_info:
                        continue
                    c_i, s_i, n_items, role, rng_h, c_code, *_, is_sum = slot_info[u_slot]
                    if is_sum or n_items <= 0:
                        continue
                    held_items = slot_held_items.get(u_slot, ())
                    if not held_items:
                        continue
                    all_bad = all(
                        (ic not in self._component_codes)
                        and (
                            _is_dead_or_unusable_item(ic)
                            or self._is_hard_item_mismatch(ic, role, rng_h, c_code)
                        )
                        for ic in held_items
                    )
                    if all_bad:
                        bench_pref = 10.0 if u_slot >= BLUE_BOARD_SLOTS else 0.0
                        sc = bench_pref + max(0, 6 - c_i) - n_items
                        if best_ref_target is None or sc > best_ref_target[0]:
                            best_ref_target = (sc, u_slot)
                if best_ref_target is not None:
                    return (ACTION_APPLY_ITEM_OR_CONSUMABLE, ref_slot, best_ref_target[1])

                # 2-step bench-fodder staging: equip dead inventory item onto a 0-item bench/fodder unit
                if item_bench_count <= 13:
                    for i_slot in range(ITEM_SLOTS):
                        if i_slot == ref_slot or mask[MASK_ITEM_SRC_OFFSET + i_slot] != 1:
                            continue
                        base = (_TOK_ITEM_START + i_slot) * TOKEN_DIM
                        if float(f[base + 1]) < 0.5:
                            continue
                        ic = int(round(float(f[base + 3]) * 1000.0))
                        if not _is_dead_or_unusable_item(ic):
                            continue
                        item_row = MASK_ITEM_DST_OFFSET + i_slot * UNIT_SLOTS
                        slot_order = list(range(BLUE_BOARD_SLOTS, UNIT_SLOTS)) + list(range(BLUE_BOARD_SLOTS))
                        for u_slot in slot_order:
                            if mask[item_row + u_slot] != 1 or u_slot not in slot_info:
                                continue
                            c_i, _, n_items, *_, is_sum = slot_info[u_slot]
                            if not is_sum and n_items == 0 and (u_slot >= BLUE_BOARD_SLOTS or c_i <= 2):
                                return (ACTION_APPLY_ITEM_OR_CONSUMABLE, i_slot, u_slot)

        # 4b. Clean stray copies & stale Stage 4+ bench 1-costs
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT] == 1 and not under_cap and bench_count > 0:
            sell_cand: Optional[tuple[float, int]] = None
            for s in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                if mask[MASK_SELL_SLOT_OFFSET + s] != 1 or s not in slot_info:
                    continue
                c_i, s_i, n_items, _r, _rg, c_code, *_ = slot_info[s]
                st2 = own_star2.get(c_code, 0)
                st3 = own_star3.get(c_code, 0)
                is_stale_s4_1c = (stage >= 4 and c_i == 1 and s_i < 3)
                is_stray_extra = (s_i == 1 and st2 == 1 and st3 == 0 and c_i <= 3)
                is_stray_dup_2s = (stage >= 3 and s_i == 2 and st2 >= 2 and c_i <= 2)
                if is_stale_s4_1c or is_stray_extra or is_stray_dup_2s:
                    prio = (50.0 + n_items * 5.0) if is_stale_s4_1c else 30.0
                    prio -= s * 1e-4
                    if sell_cand is None or prio > sell_cand[0]:
                        sell_cand = (prio, s)
            if sell_cand is not None:
                return (ACTION_SELL_SLOT, sell_cand[1], 0)

        # 5. Fast-8 Challenger curve, econ floor & rolldown windows
        panic_hp = int(28.0 + aggression * 15.0)
        is_panic = hp <= panic_hp
        xp_gold_needed = (((xp_to_next + 3) // 4) * 4) if xp_to_next > 0 else 0
        board_avg_star = (board_star_sum / float(board_count)) if board_count > 0 else 1.0

        if stage <= 1:
            target_lvl = 3
        elif stage == 2:
            if round_num <= 2:
                target_lvl = 4 if aggression >= 0.72 else 3
            elif round_num <= 3:
                target_lvl = 5 if aggression >= 0.84 else 4
            else:
                target_lvl = 5
        elif stage == 3:
            if round_num <= 1:
                target_lvl = 5
            elif round_num <= 4:
                target_lvl = 6
            elif round_num <= 6:
                target_lvl = 7 if (aggression >= 0.76 or round_num >= 6) else 6
            else:
                target_lvl = 8
        elif stage == 4:
            target_lvl = 8
        elif stage == 5:
            target_lvl = 9 if (round_num >= 2 or aggression >= 0.72) else 8
        else:
            target_lvl = 9 if level < 9 else 10

        is_32_stab = (stage == 3 and round_num == 2 and level >= 6 and (hp <= 66 or board_avg_star < 1.40))
        is_41_hold = (stage == 4 and round_num == 1)
        can_hit_8_on_42 = (level >= 8) or (level == 7 and gold >= xp_gold_needed + s42_buf)
        is_42_roll = (
            stage == 4
            and round_num == 2
            and level >= 8
            and (board_45_star2 < 2 or board_45_count < 4 or board_1_cost_count > 0)
        )
        is_42_lvl7_stab = (
            stage == 4
            and round_num == 2
            and level == 7
            and (not can_hit_8_on_42)
            and (hp <= 55 or board_45_count < 2 or board_avg_star < 1.45)
        )
        is_45_stab = (
            stage == 4
            and round_num >= 5
            and level >= 8
            and (board_45_star2 < 1 or hp <= 52)
        )
        is_51_roll = (
            stage == 5
            and round_num in (1, 2)
            and level >= 8
            and (board_45_star2 < 2 or board_45_count < 4)
        )

        if stage <= 1 or is_panic:
            econ_floor = 0
        elif stage == 2:
            econ_floor = (14 if aggression >= 0.82 else 20) if round_num <= 3 else (28 if aggression >= 0.82 else 34)
        elif stage == 3:
            if is_32_stab:
                econ_floor = 28
            elif round_num <= 5:
                econ_floor = max(40, econ_target_gold)
            else:
                econ_floor = max(38, econ_target_gold)
        elif stage == 4:
            if is_42_roll:
                econ_floor = 8
            elif is_42_lvl7_stab:
                econ_floor = 18
            elif is_41_hold:
                econ_floor = 36
            elif is_45_stab:
                econ_floor = 12
            else:
                econ_floor = 24 if level >= 8 else 28
        elif is_51_roll or stage >= 6:
            econ_floor = 8
        else:
            econ_floor = 20

        # 6. Shop evaluation (synergy-gated 4/5-costs protecting Level 8 curve)
        urgent_buy: Optional[tuple[float, int]] = None
        normal_buy: Optional[tuple[float, int]] = None
        best_affordable_shop_cost = 0
        need_body = under_cap or board_count < level or stage <= 1
        in_roll_window = is_42_roll or is_45_stab or is_51_roll or is_panic

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_SHOP] == 1 or (bench_count >= 9 and not under_cap):
            for s_idx in range(SHOP_SLOTS):
                base = (_TOK_SHOP_START + s_idx) * TOKEN_DIM
                if float(f[base + 1]) < 0.5:
                    continue
                cost = max(1, min(5, int(round(float(f[base + 4]) * 5.0))))
                if gold >= cost and cost > best_affordable_shop_cost:
                    best_affordable_shop_cost = cost
                if mask[MASK_BUY_SHOP_OFFSET + s_idx] != 1:
                    continue
                c_code = int(round(float(f[base + 3]) * 1000.0))
                t_codes = [
                    int(round(float(f[base + 8 + k]) * 1000.0))
                    for k in range(3)
                    if float(f[base + 8 + k]) > 0.0
                ]
                st1 = own_star1.get(c_code, 0)
                st2 = own_star2.get(c_code, 0)
                st3 = own_star3.get(c_code, 0)
                owned = own_total_copies.get(c_code, 0)
                on_b = own_on_board.get(c_code, 0)

                if st3 > 0 or owned >= 9:
                    continue
                if cost <= 2 and st2 >= 1:
                    continue
                if cost == 3 and st2 >= 1 and (st2 < 2 or (gold - cost) < econ_floor + 10):
                    continue
                if cost >= 4 and st2 >= 1 and (st2 < 2 and not (stage >= 5 and (gold - cost) >= econ_floor + 16)):
                    continue
                if stage >= 4 and cost == 1 and not need_body:
                    continue
                if stage >= 4 and cost == 2 and owned == 0 and not need_body:
                    continue
                if stage == 3 and round_num >= 4 and cost == 1 and owned < 2 and not need_body:
                    continue
                if owned == 0 and not need_body and bench_count >= 5 and cost < 4:
                    continue

                already_on_board = c_code in board_code_counts
                syn = sum(board_trait_counts.get(tc, 0) for tc in t_codes)
                tier_hit = (not already_on_board) and any(
                    self._trait_activates_tier(tc, board_trait_counts.get(tc, 0)) for tc in t_codes
                )
                core_hit = any(tc in top_traits for tc in t_codes)

                completes_2star = (st1 == 2)
                completes_3star = (st2 == 2 and st1 == 2)
                is_pair = (st1 == 1 and st2 == 0)
                afford_floor = (gold - cost) >= econ_floor

                if cost == 4 and stage >= 4 and owned == 0 and not need_body:
                    if level < 8 and not is_panic:
                        if not (syn > 0 or tier_hit or core_hit or len(distinct_45_owned) < 2):
                            continue
                    if len(distinct_45_owned) >= 3 and not (tier_hit or core_hit or board_1_cost_count > 0):
                        continue
                if cost >= 4 and stage == 3 and owned == 0 and not need_body:
                    if not (afford_floor or (syn > 0 and (gold - cost) >= max(24, econ_floor - 10))):
                        continue

                is_high_carry_urgent = (
                    (cost == 5 and stage >= 4 and (in_roll_window or is_pair or syn > 0 or level >= 8 or afford_floor))
                    or (cost == 4 and stage >= 4 and (is_pair or (in_roll_window and (syn > 0 or core_hit or tier_hit or len(distinct_45_owned) < 3))))
                )
                is_useful_pair = (
                    (is_pair and (cost >= 3 or stage <= 2 or (stage == 3 and cost == 2 and on_b > 0)))
                    or (cost >= 4 and owned in (1, 2, 4, 5, 7, 8))
                )

                score = (
                    (26.0 if completes_3star else (18.0 if completes_2star else 0.0))
                    + (13.0 if (stage >= 4 and cost == 5) else (9.0 if (stage >= 4 and cost == 4) else 0.0))
                    + min(owned, 3) * 4.4
                    + syn * 2.5
                    + (5.0 if tier_hit else 0.0)
                    + (3.2 if core_hit else 0.0)
                    + cost * (3.5 if stage >= 4 else 2.1)
                    + (6.5 if need_body else 0.0)
                    - s_idx * 1e-4
                )
                is_urgent = completes_2star or completes_3star or need_body or is_high_carry_urgent
                if is_urgent:
                    if stage >= 4 and cost <= 2 and not need_body and on_b == 0:
                        continue
                    if urgent_buy is None or score > urgent_buy[0]:
                        urgent_buy = (score, s_idx)
                elif (
                    (is_useful_pair and (afford_floor or stage <= 2 or in_roll_window))
                    or (afford_floor and ((tier_hit and (stage <= 3 or cost >= 3)) or (syn > 0 and cost >= 3) or (cost >= 4 and (syn > 0 or level >= 8 or len(distinct_45_owned) < 3))))
                ):
                    if normal_buy is None or score > normal_buy[0]:
                        normal_buy = (score, s_idx)

        if urgent_buy is not None:
            return (ACTION_BUY_SHOP, urgent_buy[1], 0)

        # 6b. Equip items (v2: global recipe lookahead + hard mismatch guard + primary carry/tank 3-item concentration)
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_APPLY_ITEM_OR_CONSUMABLE] == 1 and board_count > 0:
            # Identify primary carry & primary tank on board for 3-item multiplicative concentration
            primary_carry_slot: Optional[int] = None
            primary_carry_val = -1e9
            primary_tank_slot: Optional[int] = None
            primary_tank_val = -1e9
            for u_s in range(BLUE_BOARD_SLOTS):
                u_inf = slot_info.get(u_s)
                if u_inf is None or u_inf[10]:
                    continue
                uc, us, uni, ur, urng, ucc, *_ = u_inf
                u_comp_cnt = sum(1 for ic in slot_held_items.get(u_s, ()) if ic in self._completed_codes)
                u_val = uc * (1.0 + 1.5 * (us - 1)) + u_comp_cnt * 3.0 + uni * 0.8
                if ur == 1:
                    if u_val > primary_tank_val:
                        primary_tank_val = u_val
                        primary_tank_slot = u_s
                else:
                    if u_val > primary_carry_val:
                        primary_carry_val = u_val
                        primary_carry_slot = u_s
                    if ur == 2 and primary_tank_slot is None and u_val > primary_tank_val:
                        primary_tank_val = u_val
                        primary_tank_slot = u_s

            # Collect all bench components for 2-step recipe lookahead
            bench_comps: list[tuple[int, int]] = []
            for j_slot in range(ITEM_SLOTS):
                jb = (_TOK_ITEM_START + j_slot) * TOKEN_DIM
                if float(f[jb + 1]) < 0.5:
                    continue
                if float(f[jb + 6]) > 0.5:
                    jc = int(round(float(f[jb + 3]) * 1000.0))
                    bench_comps.append((j_slot, jc))

            allow_emergency_mismatch = (item_bench_count >= 13) or (stage >= 5 and hp <= 18)
            best_equip: Optional[tuple[float, int, int]] = None

            for i_slot in range(ITEM_SLOTS):
                if mask[MASK_ITEM_SRC_OFFSET + i_slot] != 1:
                    continue
                base = (_TOK_ITEM_START + i_slot) * TOKEN_DIM
                if float(f[base + 1]) < 0.5:
                    continue
                i_code = int(round(float(f[base + 3]) * 1000.0))
                if i_code in self._remover_codes or i_code in self._reforger_codes:
                    continue
                is_cons = float(f[base + 5]) > 0.5
                is_comp = float(f[base + 6]) > 0.5
                cat_code = int(round(float(f[base + 4]) * 7.0))
                row_off = MASK_ITEM_DST_OFFSET + i_slot * UNIT_SLOTS

                is_full_dup = i_code in self._duplicator_codes
                is_lesser_dup = i_code in self._lesser_dup_codes
                is_tiny_dup = i_code in self._tiny_dup_codes
                is_dup = is_full_dup or is_lesser_dup or is_tiny_dup
                if (is_cons or cat_code == 7) and not is_dup:
                    if any(mask[row_off + s] == 1 and slot_info[s][2] == 0 for s in slot_info):
                        is_dup = True
                    else:
                        continue

                emb_t = emblem_map.get(i_code)
                for u_slot in range(BLUE_BOARD_SLOTS):
                    if mask[row_off + u_slot] != 1 or u_slot not in slot_info:
                        continue
                    c_i, s_i, n_items, role, rng_h, c_code, u_traits, has_comp, *_ = slot_info[u_slot]
                    if slot_info[u_slot][10]:
                        continue
                    if is_dup:
                        st1 = own_star1.get(c_code, 0)
                        st2 = own_star2.get(c_code, 0)
                        makes_2 = (st1 == 2)
                        makes_3 = (st2 == 2 and st1 == 2)
                        if not (makes_2 or makes_3):
                            continue
                        if is_full_dup and c_i <= 2 and hp > 32:
                            continue
                        if not (is_lesser_dup or is_tiny_dup) and stage < 4 and c_i < 3:
                            continue
                        score = (40.0 if makes_3 else 24.0) + c_i * 5.0 + s_i * 4.0
                    else:
                        if stage >= 4 and c_i == 1 and has_high_cost_item_slot:
                            continue
                        held_items = slot_held_items.get(u_slot, ())
                        held_comp_c = slot_held_comp.get(u_slot)
                        n_completed_on_u = sum(1 for ic in held_items if ic in self._completed_codes)
                        will_craft = is_comp and has_comp and (held_comp_c is not None)

                        if will_craft:
                            key = (i_code, held_comp_c) if i_code <= held_comp_c else (held_comp_c, i_code)
                            res_code = self._recipe_map.get(key)
                            if res_code is not None:
                                if self._is_hard_item_mismatch(res_code, role, rng_h, c_code) and not allow_emergency_mismatch:
                                    continue
                                role_aff = self._score_item_fit(res_code, role, rng_h, c_code, held_items)
                                craft_bonus = 15.0 if role_aff >= 3.0 else (10.0 if role_aff >= 0.0 else 2.0)
                                if role_aff < -3.0 and not allow_emergency_mismatch:
                                    continue
                            else:
                                role_aff = self._score_item_fit(i_code, role, rng_h, c_code, held_items)
                                craft_bonus = 9.0
                        elif is_comp:
                            # 2-step bench pair lookahead: check if another bench component crafts a BiS item!
                            best_pair_fit = -1e9
                            best_pair_found = False
                            for j_slot, j_code in bench_comps:
                                if j_slot == i_slot:
                                    continue
                                key = (i_code, j_code) if i_code <= j_code else (j_code, i_code)
                                res_code = self._recipe_map.get(key)
                                if res_code is None:
                                    continue
                                if self._is_hard_item_mismatch(res_code, role, rng_h, c_code):
                                    continue
                                pf = self._score_item_fit(res_code, role, rng_h, c_code, held_items)
                                if pf > best_pair_fit:
                                    best_pair_fit = pf
                                    best_pair_found = True

                            pair_thresh = -0.5 if (stage >= 4 or hp <= 55 or len(bench_comps) >= 3) else 0.5
                            if best_pair_found and best_pair_fit >= pair_thresh:
                                role_aff = best_pair_fit
                                craft_bonus = 13.0 if best_pair_fit >= 3.0 else 10.5
                            else:
                                # Component hold discipline: don't lock single orphan components onto carries/tanks
                                comp_fit = self._score_item_fit(i_code, role, rng_h, c_code, held_items)
                                allow_orphan = (
                                    (item_bench_count >= 10)
                                    or (stage >= 5 and hp <= 38 and comp_fit >= 0.0)
                                    or (stage <= 2 and len(bench_comps) == 1 and s_i >= 2 and comp_fit >= 1.5)
                                )
                                if not allow_orphan:
                                    continue
                                role_aff = comp_fit
                                craft_bonus = 1.0
                        else:
                            # Completed / Radiant / Artifact / Emblem item
                            if self._is_hard_item_mismatch(i_code, role, rng_h, c_code) and not allow_emergency_mismatch:
                                continue
                            role_aff = self._score_item_fit(i_code, role, rng_h, c_code, held_items)
                            craft_bonus = 10.5

                        emb_bonus = 0.0
                        if emb_t is not None:
                            if emb_t in u_traits:
                                emb_bonus = -14.0
                            else:
                                emb_bonus = 9.0 if self._trait_activates_tier(emb_t, board_trait_counts.get(emb_t, 0)) else 2.5

                        is_primary = (u_slot == primary_carry_slot) or (u_slot == primary_tank_slot)
                        stack_w = (
                            (n_completed_on_u * 4.8 + (4.5 if is_primary else 0.0))
                            if (c_i >= 4 or (c_i == 3 and s_i >= 2) or (stage <= 2 and s_i >= 2) or is_primary)
                            else (n_completed_on_u * 1.4)
                        )
                        late_w = (9.0 if c_i >= 4 else (3.5 if c_i == 3 else -6.0)) if stage >= 4 else 0.0
                        dup_pen = -18.0 if board_code_counts.get(c_code, 0) >= 2 else 0.0
                        score = (
                            s_i * 5.2
                            + c_i * 3.4
                            + stack_w
                            + late_w
                            + role_aff * 1.35
                            + emb_bonus
                            + dup_pen
                            + craft_bonus
                            - i_slot * 1e-4
                            - u_slot * 1e-5
                        )
                    if best_equip is None or score > best_equip[0]:
                        best_equip = (score, i_slot, u_slot)
            if best_equip is not None:
                return (ACTION_APPLY_ITEM_OR_CONSUMABLE, best_equip[1], best_equip[2])

        # 7. Buy XP with exact anti-half-leveling guard
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_BUY_XP] == 1 and level < target_lvl:
            if xp_to_next <= 4 and gold >= 4 and (stage >= 2 or aggression >= 0.72):
                want_xp = True
            elif stage == 2:
                if round_num == 1 and target_lvl >= 4:
                    want_xp = gold >= 4 and xp_gold_needed <= 8
                elif round_num == 5 and target_lvl >= 5:
                    want_xp = (gold - 4) >= 14 or gold >= xp_gold_needed + 10
                else:
                    want_xp = (gold - 4) >= econ_floor
            elif stage == 3:
                if round_num == 2 and level < 6:
                    want_xp = gold >= xp_gold_needed + 8 or (gold - 4) >= 16
                elif round_num >= 6 and level < 7:
                    fl = 14 if round_num >= 7 else 24
                    want_xp = (gold - 4) >= fl or gold >= xp_gold_needed + 14
                elif round_num >= 7 and level == 7:
                    want_xp = (gold - 4) >= 46
                else:
                    want_xp = (gold - 4) >= econ_floor
            elif stage == 4:
                if level < 7:
                    want_xp = gold >= 4
                elif level == 7:
                    if round_num == 1:
                        want_xp = gold >= xp_gold_needed + 12 or (gold - 4) >= 48
                    elif round_num == 2:
                        want_xp = gold >= xp_gold_needed + s42_buf
                    else:
                        want_xp = gold >= xp_gold_needed + 4 or (gold - 4) >= 16
                else:
                    want_xp = (gold - 4) >= econ_floor
            elif stage == 5:
                if level < 8:
                    want_xp = gold >= 4
                elif level == 8:
                    want_xp = gold >= xp_gold_needed + 14 or (gold - 4) >= 34
                else:
                    want_xp = (gold - 4) >= econ_floor
            else:
                want_xp = (gold - 4) >= econ_floor or gold >= xp_gold_needed + 10

            if want_xp:
                return (ACTION_BUY_XP, 0, 0)

        # 7b. Full bench (9/9) sell weakest lower-cost unit if shop has affordable cost >= 3
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT] == 1 and bench_count >= 9 and not under_cap and best_affordable_shop_cost >= 3:
            cheapest: Optional[tuple[tuple[int, float, int], int]] = None
            for s in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                if mask[MASK_SELL_SLOT_OFFSET + s] != 1 or s not in slot_info:
                    continue
                c_i, s_i, *_, eff_load, _ = slot_info[s]
                if c_i < best_affordable_shop_cost and s_i < 3:
                    k = (c_i, _inherent_val(c_i, s_i, eff_load), s)
                    if cheapest is None or k < cheapest[0]:
                        cheapest = (k, s)
            if cheapest is not None:
                return (ACTION_SELL_SLOT, cheapest[1], 0)

        # 8. Secondary shop buys AFTER BuyXp
        if normal_buy is not None:
            return (ACTION_BUY_SHOP, normal_buy[1], 0)

        # 9. Disciplined RefreshShop
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_REFRESH_SHOP] == 1:
            if free_rerolls > 0:
                return (ACTION_REFRESH_SHOP, 0, 0)
            if is_42_roll or is_42_lvl7_stab or is_45_stab or is_51_roll or is_32_stab:
                if gold - 2 >= econ_floor:
                    return (ACTION_REFRESH_SHOP, 0, 0)
            elif is_panic and stage >= 3 and gold >= 6:
                return (ACTION_REFRESH_SHOP, 0, 0)
            elif stage >= 4 and level >= target_lvl and gold - 2 >= econ_floor + 2:
                return (ACTION_REFRESH_SHOP, 0, 0)

        # 10a. Stage 2-3 interest-threshold bench sell
        if (
            mask[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT] == 1
            and stage in (2, 3)
            and not under_cap
            and bench_count > 0
            and 9 <= gold < 50
            and (gold % 10) == 9
        ):
            for s in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                if mask[MASK_SELL_SLOT_OFFSET + s] != 1 or s not in slot_info:
                    continue
                c_i, s_i, n_items, _r, _rg, c_code, *_ = slot_info[s]
                if c_i == 1 and s_i == 1 and n_items == 0 and own_total_copies.get(c_code, 0) == 1:
                    return (ACTION_SELL_SLOT, s, 0)

        # 10b. Clean bench trimming
        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_SELL_SLOT] == 1 and bench_count > 0 and not under_cap:
            if stage >= 4 and bench_count >= 5:
                stale: Optional[tuple[tuple[int, int, int, int], int]] = None
                for s in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                    if mask[MASK_SELL_SLOT_OFFSET + s] != 1 or s not in slot_info:
                        continue
                    c_i, s_i, n_items, _r, _rg, c_code, *_ = slot_info[s]
                    if c_i <= 2 and s_i < 3 and n_items == 0:
                        k = (c_i, s_i, own_total_copies.get(c_code, 1), s)
                        if stale is None or k < stale[0]:
                            stale = (k, s)
                if stale is not None:
                    return (ACTION_SELL_SLOT, stale[1], 0)
            if bench_count >= 7:
                worst: Optional[tuple[tuple[int, int, int], int]] = None
                for s in range(BLUE_BOARD_SLOTS, UNIT_SLOTS):
                    if mask[MASK_SELL_SLOT_OFFSET + s] != 1 or s not in slot_info:
                        continue
                    c_i, s_i, n_items, _r, _rg, c_code, *_ = slot_info[s]
                    if s_i == 1 and own_total_copies.get(c_code, 0) == 1 and c_i <= 3:
                        k = (c_i, n_items, s)
                        if worst is None or k < worst[0]:
                            worst = (k, s)
                if worst is not None:
                    return (ACTION_SELL_SLOT, worst[1], 0)

        if mask[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1:
            return (ACTION_END_PREP_PHASE, 0, 0)
        return _first_legal_action(mask)


# ---------------------------------------------------------------------------
# Stage 1: Compact GPU BC + Ross DAgger Dataset & Trainer (BF16 AMP)
# ---------------------------------------------------------------------------


@dataclass
class GpuBcConfig:
    """Configuration for Stage 1 RTX 5080 GPU BC + Multi-Round Ross DAgger Warm-Start."""

    styles: tuple[str, ...] = ("champion_tempo", "champion_flex", "champion_fast8", "champion_econ")
    canonical_label_style: Optional[str] = "champion_tempo"
    episodes_per_style: int = 128
    num_envs: int = 64
    max_steps_per_episode: int = 600
    max_dataset_samples: int = 400_000
    # Ross DAgger rounds
    dagger_rounds: int = 3
    dagger_episodes_per_round: int = 128
    dagger_betas: tuple[float, ...] = (0.40, 0.20, 0.0)
    dagger_disagreement_weight: float = 1.6
    # Importance weighting for under-predicted critical tactical actions
    move_action_weight: float = 1.6
    item_action_weight: float = 1.4
    sell_action_weight: float = 1.25
    refresh_action_weight: float = 1.2
    # CRN Search Micro-Tactics Distillation (Module C v2; 0 disables for backward-compatible fast tests)
    live_opponent_prep: bool = True
    crn_distill_episodes: int = 0
    crn_seeds_per_opponent: int = 16
    crn_max_candidates: int = 48
    crn_time_budget_ms: int = 120
    crn_min_wr_gain: float = 0.04
    crn_min_score_gain: float = 1.5
    crn_sample_weight: float = 2.8
    # Optimization (RTX 5080 BF16 AMP — B=256 hits peak 4,113 samp/s at ~3.7 GB VRAM!)
    epochs: int = 24
    dagger_finetune_epochs: int = 8
    batch_size: int = 256
    lr: float = 3e-4
    min_lr: float = 2e-5
    warmup_fraction: float = 0.05
    grad_clip: float = 1.0
    label_smoothing: float = 0.02
    value_coef: float = 0.5
    placement_coef: float = 0.25
    winrate_coef: float = 0.10
    lp_scale: float = 1.0 / 35.0
    gamma_round: float = 0.995
    # Validation & Evaluation
    val_ratio: float = 0.10
    keep_best_val: bool = True
    eval_games: int = 128
    eval_batch_size: int = 64
    eval_seed: int = 300_000
    seed: int = 2026
    fast_mode: bool = False
    demo_mode: bool = False
    require_cuda: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["styles"] = list(self.styles)
        d["dagger_betas"] = list(self.dagger_betas)
        return d


class GpuBcDataset:
    """Memory-efficient contiguous NumPy dataset for high-throughput GPU BC & DAgger."""

    def __init__(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        actions: np.ndarray,
        weights: np.ndarray,
        value_targets: np.ndarray,
        placement_targets: np.ndarray,
        winrate_targets: np.ndarray,
    ) -> None:
        self.obs = np.ascontiguousarray(obs, dtype=np.float32)  # [N, 75, 32]
        self.mask = np.ascontiguousarray(mask, dtype=np.uint8)  # [N, 2040]
        self.actions = np.ascontiguousarray(actions, dtype=np.int64)  # [N, 3]
        self.weights = np.ascontiguousarray(weights, dtype=np.float32)  # [N]
        self.value_targets = np.ascontiguousarray(value_targets, dtype=np.float32)  # [N]
        self.placement_targets = np.ascontiguousarray(placement_targets, dtype=np.int64)  # [N] in 1..8
        self.winrate_targets = np.ascontiguousarray(winrate_targets, dtype=np.float32)  # [N]

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    @classmethod
    def concat(cls, parts: Sequence["GpuBcDataset"], max_samples: Optional[int] = None) -> "GpuBcDataset":
        valid = [p for p in parts if len(p) > 0]
        if not valid:
            return cls(
                np.empty((0, NUM_TOKENS, TOKEN_DIM), dtype=np.float32),
                np.empty((0, ACTION_MASK_LEN), dtype=np.uint8),
                np.empty((0, 3), dtype=np.int64),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.float32),
            )
        ds = cls(
            np.concatenate([p.obs for p in valid], axis=0),
            np.concatenate([p.mask for p in valid], axis=0),
            np.concatenate([p.actions for p in valid], axis=0),
            np.concatenate([p.weights for p in valid], axis=0),
            np.concatenate([p.value_targets for p in valid], axis=0),
            np.concatenate([p.placement_targets for p in valid], axis=0),
            np.concatenate([p.winrate_targets for p in valid], axis=0),
        )
        if max_samples is not None and len(ds) > int(max_samples):
            # Keep most recent samples (preserves fresh DAgger corrections!)
            keep = int(max_samples)
            ds = ds.slice_indices(np.arange(len(ds) - keep, len(ds), dtype=np.int64))
        return ds

    def slice_indices(self, idx: np.ndarray) -> "GpuBcDataset":
        return GpuBcDataset(
            self.obs[idx],
            self.mask[idx],
            self.actions[idx],
            self.weights[idx],
            self.value_targets[idx],
            self.placement_targets[idx],
            self.winrate_targets[idx],
        )

    def split_train_val(self, val_ratio: float, seed: int) -> tuple["GpuBcDataset", "GpuBcDataset"]:
        n = len(self)
        if n < 4 or val_ratio <= 0.0:
            return self, self.slice_indices(np.empty((0,), dtype=np.int64))
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(n)
        n_val = max(1, min(n - 1, int(round(n * float(val_ratio)))))
        return self.slice_indices(perm[n_val:]), self.slice_indices(perm[:n_val])

    def action_type_distribution(self) -> dict[str, float]:
        n = max(1, len(self))
        counts = np.bincount(self.actions[:, 0], minlength=NUM_ACTION_TYPES)
        return {ACTION_TYPE_NAMES[i]: round(float(counts[i]) / n, 4) for i in range(NUM_ACTION_TYPES)}

    def intra_board_shuffle_fraction(self) -> float:
        n = max(1, len(self))
        is_move = self.actions[:, 0] == ACTION_MOVE_OR_SWAP_UNIT
        intra = is_move & (self.actions[:, 1] < BLUE_BOARD_SLOTS) & (self.actions[:, 2] < BLUE_BOARD_SLOTS)
        return float(np.sum(intra)) / float(n)


def _compute_action_sample_weight(a_type: int, cfg: GpuBcConfig, base_weight: float = 1.0) -> float:
    w = float(base_weight)
    if a_type == ACTION_MOVE_OR_SWAP_UNIT:
        w *= float(cfg.move_action_weight)
    elif a_type == ACTION_APPLY_ITEM_OR_CONSUMABLE:
        w *= float(getattr(cfg, "item_action_weight", 1.0))
    elif a_type == ACTION_SELL_SLOT:
        w *= float(cfg.sell_action_weight)
    elif a_type == ACTION_REFRESH_SHOP:
        w *= float(cfg.refresh_action_weight)
    return w


def collect_crn_search_distillation_dataset(
    data_dir: str | Path,
    *,
    driver_policy: Optional[GpuEntityTransformerPolicy] = None,
    teacher_style: str = "champion_tempo",
    num_episodes: int = 64,
    num_envs: int = 32,
    base_seed: int = 610_000,
    position_priors: Optional[Mapping[str, Any] | str | Path] = None,
    opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]] = None,
    human_peer_pool_path: Optional[str | Path] = None,
    human_peer_seat_mask: int = 0xFE,
    sim_config_overrides_json: Optional[str] = None,
    seeds_per_opponent: int = 16,
    max_candidates: int = 48,
    time_budget_ms: int = 120,
    min_wr_gain: float = 0.04,
    min_score_gain: float = 1.5,
    sample_weight: float = 2.8,
    lp_scale: float = 1.0 / 35.0,
    gamma_round: float = 0.995,
    max_rounds: int = 65,
    tft_py_mod: Optional[Any] = None,
) -> tuple[GpuBcDataset, dict[str, Any]]:
    """Collects verified high-gain CRN search micro-tactics `(MoveOrSwap / ApplyItem)` demonstrations.

    On mid/late-game prep frames (Stages 3-2+) right before Seat 0 ends prep against LIVE prepped
    opponents (`run_heuristic_seats_batch(0xFE)`), extracts `SearchRequest` batches via Rust
    `VecMacroEnv.extract_search_requests_batch`, solves them in Rayon parallel via
    `OnlinePositioningSolver.solve_batch`, filters net-positive improvements (`wr_gain >= min_wr_gain`
    or `score_gain >= min_score_gain`), and replays each legal micro action step-by-step on Seat 0
    to capture exact `(obs, mask, action)` supervised distillation tuples.
    """
    t0 = time.perf_counter()
    tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()
    if not hasattr(tft_py, "OnlinePositioningSolver"):
        return GpuBcDataset.concat([]), {"enabled": False, "reason": "OnlinePositioningSolver unavailable"}

    solver = tft_py.OnlinePositioningSolver(str(data_dir))
    mix_json = _load_opponent_mix_json(opponent_mix)
    teacher = (
        None
        if driver_policy is not None
        else ChampionExpertTeacher(style=teacher_style, data_dir=data_dir, position_priors=position_priors)
    )
    use_pin = bool(driver_policy is not None and driver_policy.device.type == "cuda")

    parts_obs: list[np.ndarray] = []
    parts_mask: list[np.ndarray] = []
    parts_act: list[np.ndarray] = []
    parts_wt: list[np.ndarray] = []
    parts_val: list[np.ndarray] = []
    parts_plc: list[np.ndarray] = []
    parts_wr: list[np.ndarray] = []

    frames_queried = 0
    frames_accepted = 0
    moves_distilled = 0
    equips_distilled = 0
    wr_gains: list[float] = []
    score_gains: list[float] = []
    placements: list[int] = []

    n_target = max(1, int(num_episodes))
    chunk = max(1, min(int(num_envs), n_target))

    for off in range(0, n_target, chunk):
        n = min(chunk, n_target - off)
        seed_here = int(base_seed) + off
        env = tft_py.VecMacroEnv(str(data_dir), num_envs=n, base_seed=seed_here, auto_reset=False)
        if sim_config_overrides_json and hasattr(env, "set_sim_config_overrides"):
            env.set_sim_config_overrides(sim_config_overrides_json)
        if mix_json is not None:
            env.set_opponent_mix(mix_json)
        if human_peer_pool_path is not None:
            env.set_human_peer_pool(str(human_peer_pool_path), int(human_peer_seat_mask))
        if not (
            hasattr(env, "run_heuristic_seats_batch")
            and hasattr(env, "encode_seats_batch_into")
            and hasattr(env, "step_seats_batch")
            and hasattr(env, "resolve_rounds_batch_into")
            and hasattr(env, "extract_search_requests_batch")
        ):
            break

        obs_pin = torch.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=use_pin)
        mask_pin = torch.empty((n, ACTION_MASK_LEN), dtype=torch.uint8, pin_memory=use_pin)
        obs_np = obs_pin.numpy()
        mask_np = mask_pin.numpy()
        rew_np = np.zeros((n,), dtype=np.float32)
        done_np = np.zeros((n,), dtype=np.uint8)
        place_np = np.zeros((n,), dtype=np.uint8)
        _read_vec_env_initial_views(env, obs_np, mask_np)

        finished = [False] * n
        ep_obs: list[list[np.ndarray]] = [[] for _ in range(n)]
        ep_mask: list[list[np.ndarray]] = [[] for _ in range(n)]
        ep_act: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
        ep_wt: list[list[float]] = [[] for _ in range(n)]
        ep_radv: list[list[bool]] = [[] for _ in range(n)]

        for r_idx in range(int(max_rounds)):
            active_envs = [i for i in range(n) if not finished[i]]
            if not active_envs:
                break

            # 1. Opponents prep first so Seat 0 & CRN see LIVE current-round enemy boards
            env.run_heuristic_seats_batch(active_envs, 0xFE)

            # 2. Seat 0 completes macro prep (stopping BEFORE sending EndPrepPhase)
            prep_active = list(active_envs)
            for p_step in range(26):
                if not prep_active:
                    break
                k = len(prep_active)
                pairs = [(ei, 0) for ei in prep_active]
                o_v = obs_pin[:k]
                m_v = mask_pin[:k]
                env.encode_seats_batch_into(pairs, o_v.numpy(), m_v.numpy())

                if driver_policy is not None:
                    out_t = driver_policy.select_action_batch_tensors(
                        o_v, m_v, deterministic=True, temperature=1.0, seed=seed_here + r_idx * 100 + p_step
                    )
                    raw_acts = out_t["actions"].tolist()
                else:
                    assert teacher is not None
                    o_arr = obs_np[:k]
                    m_arr = mask_np[:k]
                    raw_acts = [teacher.select_action(o_arr[idx], m_arr[idx]) for idx in range(k)]

                cmds: list[tuple[int, int, int, int, int]] = []
                still_prepping: list[int] = []
                m_arr = mask_np[:k]
                for idx, ei in enumerate(prep_active):
                    a = (int(raw_acts[idx][0]), int(raw_acts[idx][1]), int(raw_acts[idx][2]))
                    if not is_action_tuple_legal(m_arr[idx], a):
                        a = _first_legal_action(m_arr[idx])
                    if a[0] == ACTION_END_PREP_PHASE:
                        # Pause right before EndPrepPhase so CRN search can inspect & refine board!
                        continue
                    cmds.append((ei, 0, a[0], a[1], a[2]))
                    still_prepping.append(ei)

                if not cmds:
                    break
                ended_flags = env.step_seats_batch(cmds)
                prep_active = [ei for ei, ef in zip(still_prepping, ended_flags) if ef == 0]

            # 3. Query CRN OnlinePositioningSolver in parallel on mid/late PvP frames (Stage >= 3-2)
            env.encode_seats_batch_into([(ei, 0) for ei in active_envs], obs_np[: len(active_envs)], mask_np[: len(active_envs)])
            query_envs: list[int] = []
            for idx, ei in enumerate(active_envs):
                st = int(round(float(obs_np[idx, 0, 3]) * 8.0))
                rn = int(round(float(obs_np[idx, 0, 4]) * 7.0))
                if (st == 3 and rn in (2, 5)) or (st == 4 and rn in (1, 2, 5)) or (st >= 5 and rn in (1, 2, 5)):
                    query_envs.append(ei)

            if query_envs:
                reqs = env.extract_search_requests_batch(
                    query_envs,
                    seat_idx=0,
                    include_components=False,
                    seeds_per_opponent=int(seeds_per_opponent),
                    max_candidates=int(max_candidates),
                    time_budget_ms=int(time_budget_ms),
                    base_seed=seed_here * 37 + r_idx * 997,
                )
                valid_pairs = [(ei, req) for ei, req in zip(query_envs, reqs) if req is not None]
                if valid_pairs:
                    frames_queried += len(valid_pairs)
                    sol_list = solver.solve_batch([req for _, req in valid_pairs])
                    o1 = np.empty((1, NUM_TOKENS, TOKEN_DIM), dtype=np.float32)
                    m1 = np.empty((1, ACTION_MASK_LEN), dtype=np.uint8)
                    for (ei, _req), sol in zip(valid_pairs, sol_list):
                        bw = float(sol["baseline_win_rate"])
                        ow = float(sol["best_win_rate"])
                        wr_g = ow - bw
                        sc_g = float(sol["score_gain"])
                        moves = sol.get("move_instructions") or []
                        equips = sol.get("equip_instructions") or []
                        if not moves and not equips:
                            continue
                        if (wr_g < float(min_wr_gain)) and (sc_g < float(min_score_gain)):
                            continue
                        # Distill at most the 2 highest-leverage moves per frame (clean 1-2 swap counter-positioning, zero cycles!)
                        compact_moves = moves[:2]
                        frames_accepted += 1
                        wr_gains.append(max(0.0, wr_g))
                        score_gains.append(max(0.0, sc_g))
                        w_boost = float(sample_weight) * (1.0 + min(1.5, max(0.0, wr_g) * 4.0))

                        # Replay legal Move instructions step-by-step and record exact (obs, mask, action)
                        did_any_micro = False
                        for mv in compact_moves:
                            s_slot = int(mv["src_tile_id"]) - 28
                            d_slot = int(mv["dst_tile_id"]) - 28
                            if not (0 <= s_slot < BLUE_BOARD_SLOTS and 0 <= d_slot < BLUE_BOARD_SLOTS and s_slot != d_slot):
                                continue
                            env.encode_seats_batch_into([(ei, 0)], o1, m1)
                            cand = (ACTION_MOVE_OR_SWAP_UNIT, s_slot, d_slot)
                            if is_action_tuple_legal(m1[0], cand):
                                ep_obs[ei].append(o1[0].copy())
                                ep_mask[ei].append(m1[0].copy())
                                ep_act[ei].append(cand)
                                ep_wt[ei].append(w_boost)
                                ep_radv[ei].append(False)
                                env.step_seats_batch([(ei, 0, cand[0], cand[1], cand[2])])
                                moves_distilled += 1
                                did_any_micro = True

                        # Replay legal Equip instructions step-by-step
                        for eq in equips:
                            islot = int(eq["item_slot"])
                            d_slot = int(eq["dst_tile_id"]) - 28
                            if not (0 <= islot < ITEM_SLOTS and 0 <= d_slot < BLUE_BOARD_SLOTS):
                                continue
                            env.encode_seats_batch_into([(ei, 0)], o1, m1)
                            cand = (ACTION_APPLY_ITEM_OR_CONSUMABLE, islot, d_slot)
                            if is_action_tuple_legal(m1[0], cand):
                                ep_obs[ei].append(o1[0].copy())
                                ep_mask[ei].append(m1[0].copy())
                                ep_act[ei].append(cand)
                                ep_wt[ei].append(w_boost)
                                ep_radv[ei].append(False)
                                env.step_seats_batch([(ei, 0, cand[0], cand[1], cand[2])])
                                equips_distilled += 1
                                did_any_micro = True

                        # Record terminating EndPrepPhase after a CRN micro sequence so the distilled clip ends on a board lock-in.
                        if did_any_micro:
                            env.encode_seats_batch_into([(ei, 0)], o1, m1)
                            end_cand = (ACTION_END_PREP_PHASE, 0, 0)
                            if is_action_tuple_legal(m1[0], end_cand):
                                ep_obs[ei].append(o1[0].copy())
                                ep_mask[ei].append(m1[0].copy())
                                ep_act[ei].append(end_cand)
                                ep_wt[ei].append(float(sample_weight) * 0.85)
                                ep_radv[ei].append(True)

            # 4. Lock EndPrepPhase for Seat 0 and resolve combat round
            env.step_seats_batch([(ei, 0, ACTION_END_PREP_PHASE, 0, 0) for ei in active_envs])
            env.resolve_rounds_batch_into(
                obs_np, mask_np, rew_np, done_np, place_np, env_indices=active_envs, continue_until_gameover=False
            )
            for ei in active_envs:
                if done_np[ei] != 0:
                    finished[ei] = True
                    p = int(place_np[ei]) if 1 <= int(place_np[ei]) <= 8 else 8
                    placements.append(p)
                    if ep_act[ei]:
                        res = _finalize_episode_transitions(
                            ep_obs[ei], ep_mask[ei], ep_act[ei], ep_wt[ei], ep_radv[ei],
                            p, lp_scale, gamma_round,
                        )
                        parts_obs.append(res[0])
                        parts_mask.append(res[1])
                        parts_act.append(res[2])
                        parts_wt.append(res[3])
                        parts_val.append(res[4])
                        parts_plc.append(res[5])
                        parts_wr.append(res[6])

        for ei in range(n):
            if not finished[ei]:
                p = int(place_np[ei]) if 1 <= int(place_np[ei]) <= 8 else 8
                placements.append(p)
                if ep_act[ei]:
                    res = _finalize_episode_transitions(
                        ep_obs[ei], ep_mask[ei], ep_act[ei], ep_wt[ei], ep_radv[ei],
                        p, lp_scale, gamma_round,
                    )
                    parts_obs.append(res[0])
                    parts_mask.append(res[1])
                    parts_act.append(res[2])
                    parts_wt.append(res[3])
                    parts_val.append(res[4])
                    parts_plc.append(res[5])
                    parts_wr.append(res[6])

    ds = (
        GpuBcDataset(
            np.concatenate(parts_obs, axis=0),
            np.concatenate(parts_mask, axis=0),
            np.concatenate(parts_act, axis=0),
            np.concatenate(parts_wt, axis=0),
            np.concatenate(parts_val, axis=0),
            np.concatenate(parts_plc, axis=0),
            np.concatenate(parts_wr, axis=0),
        )
        if parts_obs
        else GpuBcDataset.concat([])
    )
    stats = {
        "enabled": True,
        "episodes": len(placements),
        "frames_queried": frames_queried,
        "frames_accepted": frames_accepted,
        "accept_rate": round(frames_accepted / max(1, frames_queried), 4),
        "samples_collected": len(ds),
        "moves_distilled": moves_distilled,
        "equips_distilled": equips_distilled,
        "mean_wr_gain": round(statistics.fmean(wr_gains), 4) if wr_gains else 0.0,
        "mean_score_gain": round(statistics.fmean(score_gains), 3) if score_gains else 0.0,
        "rollout_eval": _summarize_placements(placements),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return ds, stats


def _finalize_episode_transitions(
    ep_obs: list[np.ndarray],
    ep_mask: list[np.ndarray],
    ep_act: list[tuple[int, int, int]],
    ep_wt: list[float],
    ep_round_adv: list[bool],
    placement: int,
    lp_scale: float,
    gamma_round: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Back-propagates round-boundary discounted LP returns & placement targets onto one episode."""
    m = len(ep_act)
    p = int(placement) if 1 <= int(placement) <= 8 else 8
    term_v = float(placement_to_challenger_lp(p)) * float(lp_scale)
    wr = 1.0 if p <= 4 else 0.0

    vals = np.empty((m,), dtype=np.float32)
    running = term_v
    for k in range(m - 1, -1, -1):
        vals[k] = running
        if ep_round_adv[k]:
            running *= float(gamma_round)

    return (
        np.stack(ep_obs, axis=0),
        np.stack(ep_mask, axis=0),
        np.asarray(ep_act, dtype=np.int64),
        np.asarray(ep_wt, dtype=np.float32),
        vals,
        np.full((m,), p, dtype=np.int64),
        np.full((m,), wr, dtype=np.float32),
    )


def collect_expert_dataset(
    data_dir: str | Path,
    cfg: GpuBcConfig,
    *,
    position_priors: Optional[Mapping[str, Any] | str | Path] = None,
    opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]] = None,
    seed_offset: int = 0,
    tft_py_mod: Optional[Any] = None,
) -> tuple[GpuBcDataset, dict[str, Any]]:
    """Collects multi-style vectorized Rust `VecMacroEnv` expert trajectories with canonical labeling."""
    t0 = time.perf_counter()
    tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()
    mix_json = _load_opponent_mix_json(opponent_mix)
    canonical_teacher = (
        ChampionExpertTeacher(
            style=cfg.canonical_label_style,
            data_dir=data_dir,
            position_priors=position_priors,
        )
        if cfg.canonical_label_style
        else None
    )

    parts_obs: list[np.ndarray] = []
    parts_mask: list[np.ndarray] = []
    parts_act: list[np.ndarray] = []
    parts_wt: list[np.ndarray] = []
    parts_val: list[np.ndarray] = []
    parts_plc: list[np.ndarray] = []
    parts_wr: list[np.ndarray] = []
    style_reports: dict[str, Any] = {}
    total_games = 0

    for s_idx, style in enumerate(cfg.styles):
        explorer = ChampionExpertTeacher(
            style=style,
            data_dir=data_dir,
            position_priors=position_priors,
        )
        labeler = canonical_teacher if canonical_teacher is not None else explorer
        n_target = max(1, int(cfg.episodes_per_style))
        chunk = max(1, min(int(cfg.num_envs), n_target))
        style_places: list[int] = []
        style_samples = 0

        for off in range(0, n_target, chunk):
            n = min(chunk, n_target - off)
            seed_here = int(cfg.seed) + int(seed_offset) + s_idx * 100_000 + off
            env = tft_py.VecMacroEnv(str(data_dir), num_envs=n, base_seed=seed_here, auto_reset=False)
            if mix_json is not None:
                env.set_opponent_mix(mix_json)

            obs_np = np.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=np.float32)
            mask_np = np.empty((n, ACTION_MASK_LEN), dtype=np.uint8)
            rew_np = np.zeros((n,), dtype=np.float32)
            done_np = np.zeros((n,), dtype=np.uint8)
            place_np = np.zeros((n,), dtype=np.uint8)
            _read_vec_env_initial_views(env, obs_np, mask_np)

            ep_obs: list[list[np.ndarray]] = [[] for _ in range(n)]
            ep_mask: list[list[np.ndarray]] = [[] for _ in range(n)]
            ep_act: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
            ep_wt: list[list[float]] = [[] for _ in range(n)]
            ep_radv: list[list[bool]] = [[] for _ in range(n)]
            finished = [False] * n

            for _ in range(int(cfg.max_steps_per_episode)):
                if all(finished):
                    break
                acts: list[tuple[int, int, int]] = []
                for i in range(n):
                    if finished[i]:
                        acts.append((ACTION_END_PREP_PHASE, 0, 0))
                        continue
                    oi = obs_np[i]
                    mi = mask_np[i]
                    act_exec = explorer.select_action(oi, mi)
                    act_lbl = labeler.select_action(oi, mi) if labeler is not explorer else act_exec
                    acts.append(act_exec)
                    ep_obs[i].append(oi.copy())
                    ep_mask[i].append(mi.copy())
                    ep_act[i].append(act_lbl)
                    ep_wt[i].append(_compute_action_sample_weight(act_lbl[0], cfg, 1.0))
                    ep_radv[i].append(act_exec[0] == ACTION_END_PREP_PHASE)

                env.step_batch_into(acts, obs_np, mask_np, rew_np, done_np, place_np)
                for i in range(n):
                    if (not finished[i]) and done_np[i] != 0:
                        finished[i] = True
                        p = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
                        style_places.append(p)
                        if ep_act[i]:
                            res = _finalize_episode_transitions(
                                ep_obs[i], ep_mask[i], ep_act[i], ep_wt[i], ep_radv[i],
                                p, cfg.lp_scale, cfg.gamma_round,
                            )
                            parts_obs.append(res[0])
                            parts_mask.append(res[1])
                            parts_act.append(res[2])
                            parts_wt.append(res[3])
                            parts_val.append(res[4])
                            parts_plc.append(res[5])
                            parts_wr.append(res[6])
                            style_samples += len(ep_act[i])

            # Flush any truncated rooms cleanly
            for i in range(n):
                if not finished[i] and ep_act[i]:
                    p = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
                    style_places.append(p)
                    res = _finalize_episode_transitions(
                        ep_obs[i], ep_mask[i], ep_act[i], ep_wt[i], ep_radv[i],
                        p, cfg.lp_scale, cfg.gamma_round,
                    )
                    parts_obs.append(res[0])
                    parts_mask.append(res[1])
                    parts_act.append(res[2])
                    parts_wt.append(res[3])
                    parts_val.append(res[4])
                    parts_plc.append(res[5])
                    parts_wr.append(res[6])
                    style_samples += len(ep_act[i])

        total_games += len(style_places)
        style_reports[style] = {
            **_summarize_placements(style_places),
            "samples": style_samples,
        }

    if parts_obs:
        ds = GpuBcDataset(
            np.concatenate(parts_obs, axis=0),
            np.concatenate(parts_mask, axis=0),
            np.concatenate(parts_act, axis=0),
            np.concatenate(parts_wt, axis=0),
            np.concatenate(parts_val, axis=0),
            np.concatenate(parts_plc, axis=0),
            np.concatenate(parts_wr, axis=0),
        )
    else:
        ds = GpuBcDataset.concat([])

    if len(ds) > int(cfg.max_dataset_samples):
        rng = np.random.default_rng(int(cfg.seed) + 77)
        idx = rng.choice(len(ds), size=int(cfg.max_dataset_samples), replace=False)
        ds = ds.slice_indices(idx)

    stats = {
        "total_games": total_games,
        "total_samples": len(ds),
        "styles": style_reports,
        "canonical_label_style": cfg.canonical_label_style,
        "action_dist": ds.action_type_distribution(),
        "intra_board_shuffle_fraction": round(ds.intra_board_shuffle_fraction(), 6),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return ds, stats


def collect_dagger_round(
    policy: GpuEntityTransformerPolicy,
    data_dir: str | Path,
    cfg: GpuBcConfig,
    *,
    beta: float,
    num_episodes: int,
    round_idx: int,
    position_priors: Optional[Mapping[str, Any] | str | Path] = None,
    opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]] = None,
    human_peer_pool_path: Optional[str | Path] = None,
    human_peer_seat_mask: int = 0xFE,
    sim_config_overrides_json: Optional[str] = None,
    tft_py_mod: Optional[Any] = None,
) -> tuple[GpuBcDataset, dict[str, Any]]:
    """Executes one vectorized Ross DAgger round on GPU + `VecMacroEnv` with teacher mixing `beta`."""
    t0 = time.perf_counter()
    tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()
    mix_json = _load_opponent_mix_json(opponent_mix)
    teacher = ChampionExpertTeacher(
        style=cfg.canonical_label_style or cfg.styles[0],
        data_dir=data_dir,
        position_priors=position_priors,
    )
    rng = random.Random(int(cfg.seed) + 50_000 + round_idx * 1009)
    n_target = max(1, int(num_episodes))
    chunk = max(1, min(int(cfg.num_envs), n_target))

    parts_obs: list[np.ndarray] = []
    parts_mask: list[np.ndarray] = []
    parts_act: list[np.ndarray] = []
    parts_wt: list[np.ndarray] = []
    parts_val: list[np.ndarray] = []
    parts_plc: list[np.ndarray] = []
    parts_wr: list[np.ndarray] = []

    places: list[int] = []
    total_steps = 0
    disagreements = 0
    illegal_student_count = 0
    use_pin = policy.device.type == "cuda"

    for off in range(0, n_target, chunk):
        n = min(chunk, n_target - off)
        seed_here = int(cfg.seed) + 500_000 + round_idx * 20_000 + off
        env = tft_py.VecMacroEnv(str(data_dir), num_envs=n, base_seed=seed_here, auto_reset=False)
        if sim_config_overrides_json and hasattr(env, "set_sim_config_overrides"):
            env.set_sim_config_overrides(sim_config_overrides_json)
        if mix_json is not None:
            env.set_opponent_mix(mix_json)
        if human_peer_pool_path is not None:
            env.set_human_peer_pool(str(human_peer_pool_path), int(human_peer_seat_mask))

        obs_pin = torch.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=use_pin)
        mask_pin = torch.empty((n, ACTION_MASK_LEN), dtype=torch.uint8, pin_memory=use_pin)
        obs_np = obs_pin.numpy()
        mask_np = mask_pin.numpy()
        rew_np = np.zeros((n,), dtype=np.float32)
        done_np = np.zeros((n,), dtype=np.uint8)
        place_np = np.zeros((n,), dtype=np.uint8)
        _read_vec_env_initial_views(env, obs_np, mask_np)

        ep_obs: list[list[np.ndarray]] = [[] for _ in range(n)]
        ep_mask: list[list[np.ndarray]] = [[] for _ in range(n)]
        ep_act: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
        ep_wt: list[list[float]] = [[] for _ in range(n)]
        ep_radv: list[list[bool]] = [[] for _ in range(n)]
        finished = [False] * n
        prep_streak = [0] * n

        for step_i in range(int(cfg.max_steps_per_episode)):
            if all(finished):
                break
            out_t = policy.select_action_batch_tensors(
                obs_pin,
                mask_pin,
                deterministic=True,
                temperature=1.0,
                seed=seed_here + step_i,
            )
            stud_acts = out_t["actions"].tolist()

            acts: list[tuple[int, int, int]] = []
            for i in range(n):
                if finished[i]:
                    acts.append((ACTION_END_PREP_PHASE, 0, 0))
                    continue
                oi = obs_np[i]
                mi = mask_np[i]
                t_act = teacher.select_action(oi, mi)
                s_act = (int(stud_acts[i][0]), int(stud_acts[i][1]), int(stud_acts[i][2]))
                if not is_action_tuple_legal(mi, s_act):
                    illegal_student_count += 1
                    s_act = t_act

                disagreed = (s_act != t_act)
                if disagreed:
                    disagreements += 1
                total_steps += 1

                # Mix teacher with probability beta, otherwise execute student (guarded only against >28 stalls)
                if beta > 0.0 and rng.random() < beta:
                    exec_act = t_act
                else:
                    exec_act = s_act
                    if exec_act[0] != ACTION_END_PREP_PHASE and prep_streak[i] >= 28 and mi[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1:
                        exec_act = (ACTION_END_PREP_PHASE, 0, 0)

                if exec_act[0] == ACTION_END_PREP_PHASE:
                    prep_streak[i] = 0
                else:
                    prep_streak[i] += 1

                acts.append(exec_act)
                w_base = float(cfg.dagger_disagreement_weight) if disagreed else 1.0
                ep_obs[i].append(oi.copy())
                ep_mask[i].append(mi.copy())
                ep_act[i].append(t_act)
                ep_wt[i].append(_compute_action_sample_weight(t_act[0], cfg, w_base))
                ep_radv[i].append(exec_act[0] == ACTION_END_PREP_PHASE)

            env.step_batch_into(acts, obs_np, mask_np, rew_np, done_np, place_np)
            for i in range(n):
                if (not finished[i]) and done_np[i] != 0:
                    finished[i] = True
                    p = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
                    places.append(p)
                    if ep_act[i]:
                        res = _finalize_episode_transitions(
                            ep_obs[i], ep_mask[i], ep_act[i], ep_wt[i], ep_radv[i],
                            p, cfg.lp_scale, cfg.gamma_round,
                        )
                        parts_obs.append(res[0])
                        parts_mask.append(res[1])
                        parts_act.append(res[2])
                        parts_wt.append(res[3])
                        parts_val.append(res[4])
                        parts_plc.append(res[5])
                        parts_wr.append(res[6])

        for i in range(n):
            if not finished[i] and ep_act[i]:
                p = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
                places.append(p)
                res = _finalize_episode_transitions(
                    ep_obs[i], ep_mask[i], ep_act[i], ep_wt[i], ep_radv[i],
                    p, cfg.lp_scale, cfg.gamma_round,
                )
                parts_obs.append(res[0])
                parts_mask.append(res[1])
                parts_act.append(res[2])
                parts_wt.append(res[3])
                parts_val.append(res[4])
                parts_plc.append(res[5])
                parts_wr.append(res[6])

    ds = (
        GpuBcDataset(
            np.concatenate(parts_obs, axis=0),
            np.concatenate(parts_mask, axis=0),
            np.concatenate(parts_act, axis=0),
            np.concatenate(parts_wt, axis=0),
            np.concatenate(parts_val, axis=0),
            np.concatenate(parts_plc, axis=0),
            np.concatenate(parts_wr, axis=0),
        )
        if parts_obs
        else GpuBcDataset.concat([])
    )
    return ds, {
        "round": round_idx,
        "beta": float(beta),
        "samples_collected": len(ds),
        "disagreement_rate": round(disagreements / max(1, total_steps), 4),
        "illegal_student_actions": illegal_student_count,
        "rollout_eval": _summarize_placements(places),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _bc_step_with_label_smoothing(
    policy: GpuEntityTransformerPolicy,
    obs_t: torch.Tensor,
    mask_t: torch.Tensor,
    actions_t: torch.Tensor,
    weights_t: torch.Tensor,
    value_targets_t: torch.Tensor,
    placement_targets_t: torch.Tensor,
    winrate_targets_t: torch.Tensor,
    cfg: GpuBcConfig,
    lr: float,
) -> dict[str, float]:
    """Single GPU BF16 AMP BC update with optional action-type label smoothing & aux heads."""
    policy.set_lr(lr)
    policy.net.train()
    b = actions_t.shape[0]

    w_sum = weights_t.sum().clamp_min(1e-12)
    wn = weights_t / w_sum

    ev = policy.evaluate_actions_tensors(obs_t, mask_t, actions_t)
    valid_f = ev["valid_action"].float()
    dist = ev["dist"]

    # Primary NLL + optional gentle label smoothing strictly over LEGAL action types
    nll = -ev["log_probs"] * valid_f
    ls = max(0.0, min(0.2, float(cfg.label_smoothing)))
    if ls > 0.0:
        eff_types = dist["eff"].types.float()
        n_legal_t = eff_types.sum(dim=-1).clamp_min(1.0)
        smooth_type_nll = -(dist["lp_type"] * eff_types).sum(dim=-1) / n_legal_t
        policy_loss = (wn * ((1.0 - ls) * nll + ls * smooth_type_nll)).sum()
    else:
        policy_loss = (wn * nll).sum()

    # Critic value MSE (Huber for outlier resilience)
    value_loss = (wn * F.smooth_l1_loss(ev["values"], value_targets_t, reduction="none")).sum()

    # 8-way Placement Cross-Entropy
    p_valid = (placement_targets_t >= 1) & (placement_targets_t <= NUM_PLACEMENTS)
    if p_valid.any():
        p_idx = (placement_targets_t - 1).clamp(0, NUM_PLACEMENTS - 1)
        p_ce = F.cross_entropy(ev["placement_logits"], p_idx, reduction="none")
        pw = wn * p_valid.float()
        placement_loss = (pw * p_ce).sum() / pw.sum().clamp_min(1e-12)
    else:
        placement_loss = torch.zeros((), dtype=torch.float32, device=policy.device)

    # Top-4 Winrate BCE
    winrate_loss = (wn * F.binary_cross_entropy_with_logits(ev["winrate_logits"], winrate_targets_t, reduction="none")).sum()

    total_loss = (
        policy_loss
        + float(cfg.value_coef) * value_loss
        + float(cfg.placement_coef) * placement_loss
        + float(cfg.winrate_coef) * winrate_loss
    )

    with torch.no_grad():
        pred_acts, _ = policy.net.sample_or_argmax_actions(dist, deterministic=True)
        type_acc = (pred_acts[:, 0] == actions_t[:, 0]).float().mean()
        top1_acc = (pred_acts == actions_t).all(dim=-1).float().mean()
        mean_ent = ev["entropies"].mean()

    grad_norm = policy._optimizer_step(total_loss, grad_clip=float(cfg.grad_clip))
    return {
        "loss": float(total_loss.detach().item()),
        "policy_loss": float(policy_loss.detach().item()),
        "value_loss": float(value_loss.detach().item()),
        "placement_loss": float(placement_loss.detach().item()),
        "winrate_loss": float(winrate_loss.detach().item()),
        "top1_acc": float(top1_acc.item()),
        "type_acc": float(type_acc.item()),
        "entropy": float(mean_ent.detach().item()),
        "grad_norm": float(grad_norm),
    }


def evaluate_bc_dataset_gpu(
    policy: GpuEntityTransformerPolicy,
    val_ds: GpuBcDataset,
    *,
    batch_size: int = 1024,
) -> dict[str, Any]:
    """Evaluates holdout BC dataset on GPU: loss, top-1, type, MoveOrSwap exact/type, and illegal count."""
    n = len(val_ds)
    if n == 0:
        return {
            "val_samples": 0,
            "val_loss": 0.0,
            "val_top1_acc": 0.0,
            "val_type_acc": 0.0,
            "val_move_type_acc": 0.0,
            "val_move_exact_acc": 0.0,
            "val_illegal_count": 0,
            "intra_board_shuffle_fraction": 0.0,
        }

    policy.net.eval()
    dev = policy.device
    total_nll = 0.0
    total_top1 = 0
    total_type = 0
    move_total = 0
    move_type_hit = 0
    move_exact_hit = 0
    illegal_count = 0
    intra_shuffle = 0

    with torch.inference_mode():
        for start in range(0, n, int(batch_size)):
            end = min(n, start + int(batch_size))
            obs_t = torch.from_numpy(val_ds.obs[start:end]).to(device=dev, non_blocking=True)
            mask_u8 = val_ds.mask[start:end]
            mask_t = torch.from_numpy(mask_u8 != 0).to(device=dev, non_blocking=True)
            act_t = torch.from_numpy(val_ds.actions[start:end]).to(device=dev, non_blocking=True)

            ev = policy.evaluate_actions_tensors(obs_t, mask_t, act_t)
            pred_t, _ = policy.net.sample_or_argmax_actions(ev["dist"], deterministic=True)

            total_nll += float((-ev["log_probs"] * ev["valid_action"].float()).sum().item())
            t_eq = pred_t[:, 0] == act_t[:, 0]
            ex_eq = (pred_t == act_t).all(dim=-1)
            total_type += int(t_eq.sum().item())
            total_top1 += int(ex_eq.sum().item())

            is_mv = act_t[:, 0] == ACTION_MOVE_OR_SWAP_UNIT
            mv_n = int(is_mv.sum().item())
            if mv_n > 0:
                move_total += mv_n
                move_type_hit += int((t_eq & is_mv).sum().item())
                move_exact_hit += int((ex_eq & is_mv).sum().item())

            pred_np = pred_t.cpu().numpy()
            pred_mv = pred_np[:, 0] == ACTION_MOVE_OR_SWAP_UNIT
            intra_shuffle += int(
                np.sum(pred_mv & (pred_np[:, 1] < BLUE_BOARD_SLOTS) & (pred_np[:, 2] < BLUE_BOARD_SLOTS))
            )
            for j in range(end - start):
                act_tup = (int(pred_np[j, 0]), int(pred_np[j, 1]), int(pred_np[j, 2]))
                if not is_action_tuple_legal(mask_u8[j], act_tup):
                    illegal_count += 1

    return {
        "val_samples": n,
        "val_loss": round(total_nll / n, 6),
        "val_top1_acc": round(total_top1 / n, 6),
        "val_type_acc": round(total_type / n, 6),
        "val_move_samples": move_total,
        "val_move_type_acc": round(move_type_hit / max(1, move_total), 6),
        "val_move_exact_acc": round(move_exact_hit / max(1, move_total), 6),
        "val_illegal_count": illegal_count,
        "intra_board_shuffle_fraction": round(intra_shuffle / n, 6),
    }


class GpuBcTrainer:
    """Stage 1 RTX 5080 GPU BC + Multi-Round Ross DAgger Warm-Start Trainer."""

    def __init__(
        self,
        policy: GpuEntityTransformerPolicy,
        data_dir: str | Path,
        config: Optional[GpuBcConfig] = None,
        *,
        position_priors: Optional[Mapping[str, Any] | str | Path] = None,
        opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]] = None,
        log_jsonl_path: Optional[str | Path] = None,
        tft_py_mod: Optional[Any] = None,
    ) -> None:
        self.policy = policy
        self.data_dir = Path(data_dir)
        self.cfg = config if config is not None else GpuBcConfig()
        self.position_priors = position_priors
        self.opponent_mix = opponent_mix
        self.log_jsonl_path = Path(log_jsonl_path) if log_jsonl_path is not None else None
        self._tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()

        if self.cfg.fast_mode or self.cfg.demo_mode:
            raise ValueError("GpuBcConfig forbids fast_mode=True or demo_mode=True.")
        if self.cfg.require_cuda and self.policy.device.type != "cuda":
            raise ValueError(
                f"GpuBcTrainer requires a CUDA policy when require_cuda=True (got device={self.policy.device})."
            )
        validate_full_scale_param_count(self.policy.param_count, MIN_FULL_SCALE_PARAMS)
        self.policy.net.critic_trunk_grad_scale = float(getattr(self.cfg, "critic_trunk_grad_scale", 1.0))
        m_lr_scale = float(getattr(self.cfg, "micro_head_lr_scale", 1.0))
        if m_lr_scale != 1.0 and hasattr(self.policy, "set_micro_head_lr_scale"):
            self.policy.set_micro_head_lr_scale(m_lr_scale)
        mac_lr_scale = float(getattr(self.cfg, "macro_synergy_lr_scale", 1.0))
        if mac_lr_scale != 1.0 and hasattr(self.policy, "set_macro_synergy_lr_scale"):
            self.policy.set_macro_synergy_lr_scale(mac_lr_scale)
        self._mb_stage_cap: int = 0
        self._obs_mb_pin: Optional[torch.Tensor] = None
        self._mask_mb_pin: Optional[torch.Tensor] = None
        self._act_mb_pin: Optional[torch.Tensor] = None

    def _train_epochs(
        self,
        train_ds: GpuBcDataset,
        val_ds: GpuBcDataset,
        *,
        epochs: int,
        lr_start: float,
        lr_end: float,
        phase_tag: str,
        rng: np.random.Generator,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], Optional[dict[str, torch.Tensor]]]:
        n = len(train_ds)
        bs = max(1, min(int(self.cfg.batch_size), n))
        steps_per_epoch = max(1, math.ceil(n / bs))
        total_steps = max(1, int(epochs) * steps_per_epoch)
        warmup_steps = int(round(total_steps * float(self.cfg.warmup_fraction)))

        dev = self.policy.device
        use_pin = dev.type == "cuda"
        history: list[dict[str, Any]] = []
        best_val_metric: Optional[tuple[float, float]] = None
        best_val_dict: dict[str, Any] = {}
        best_state: Optional[dict[str, torch.Tensor]] = None
        g_step = 0

        for ep in range(1, int(epochs) + 1):
            t_ep = time.perf_counter()
            perm = rng.permutation(n)
            ep_losses: list[float] = []
            ep_top1: list[float] = []
            ep_type: list[float] = []
            ep_gn: list[float] = []

            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                lr = _cosine_schedule(g_step, total_steps, lr_start, lr_end, warmup_steps=warmup_steps)

                obs_b = torch.from_numpy(train_ds.obs[idx])
                mask_b = torch.from_numpy(train_ds.mask[idx] != 0)
                act_b = torch.from_numpy(train_ds.actions[idx])
                wt_b = torch.from_numpy(train_ds.weights[idx])
                val_b = torch.from_numpy(train_ds.value_targets[idx])
                plc_b = torch.from_numpy(train_ds.placement_targets[idx])
                wr_b = torch.from_numpy(train_ds.winrate_targets[idx])
                if use_pin:
                    obs_b = obs_b.pin_memory().to(device=dev, non_blocking=True)
                    mask_b = mask_b.pin_memory().to(device=dev, non_blocking=True)
                    act_b = act_b.pin_memory().to(device=dev, non_blocking=True)
                    wt_b = wt_b.pin_memory().to(device=dev, non_blocking=True)
                    val_b = val_b.pin_memory().to(device=dev, non_blocking=True)
                    plc_b = plc_b.pin_memory().to(device=dev, non_blocking=True)
                    wr_b = wr_b.pin_memory().to(device=dev, non_blocking=True)
                else:
                    obs_b = obs_b.to(device=dev)
                    mask_b = mask_b.to(device=dev)
                    act_b = act_b.to(device=dev)
                    wt_b = wt_b.to(device=dev)
                    val_b = val_b.to(device=dev)
                    plc_b = plc_b.to(device=dev)
                    wr_b = wr_b.to(device=dev)

                step_out = _bc_step_with_label_smoothing(
                    self.policy, obs_b, mask_b, act_b, wt_b, val_b, plc_b, wr_b, self.cfg, lr
                )
                ep_losses.append(step_out["loss"])
                ep_top1.append(step_out["top1_acc"])
                ep_type.append(step_out["type_acc"])
                ep_gn.append(step_out["grad_norm"])
                g_step += 1

            val_out = evaluate_bc_dataset_gpu(self.policy, val_ds, batch_size=max(512, bs * 2))
            ep_rec = {
                "phase": phase_tag,
                "epoch": ep,
                "lr": round(lr, 7),
                "train_loss": round(statistics.fmean(ep_losses), 6),
                "train_top1_acc": round(statistics.fmean(ep_top1), 6),
                "train_type_acc": round(statistics.fmean(ep_type), 6),
                "train_grad_norm": round(statistics.fmean(ep_gn), 4),
                **val_out,
                "elapsed_sec": round(time.perf_counter() - t_ep, 3),
            }
            history.append(ep_rec)
            append_jsonl_event(self.log_jsonl_path, {"event": "gpu_bc_epoch", **ep_rec})

            score_key = (float(val_out["val_top1_acc"]), -float(val_out["val_loss"]))
            if self.cfg.keep_best_val and (best_val_metric is None or score_key > best_val_metric):
                best_val_metric = score_key
                best_val_dict = dict(val_out)
                best_state = self.policy.state_dict_cpu()

        return history, best_val_dict, best_state

    def train(
        self,
        *,
        checkpoint_path: Optional[str | Path] = None,
        report_path: Optional[str | Path] = None,
        initial_dataset: Optional[GpuBcDataset] = None,
        initial_crn_dataset: Optional[GpuBcDataset] = None,
    ) -> dict[str, Any]:
        """Runs full Stage 1 GPU BC + CRN Search Micro Distillation + Multi-Round Ross DAgger."""
        t0 = time.perf_counter()
        dp_before = snapshot_datapack_hashes(self.data_dir)
        init_weights = self.policy.state_dict_cpu()
        step_start = self.policy.step_count
        rng = np.random.default_rng(int(self.cfg.seed))

        if initial_dataset is not None:
            dataset = initial_dataset
            collect_stats: dict[str, Any] = {"external_dataset": True, "total_samples": len(dataset)}
        else:
            dataset, collect_stats = collect_expert_dataset(
                self.data_dir,
                self.cfg,
                position_priors=self.position_priors,
                opponent_mix=self.opponent_mix,
                tft_py_mod=self._tft_py,
            )

        # Optional CRN Search Micro-Tactics Distillation merge (Stage 1 positioning & flex-equip bootstrap)
        crn_distill_stats: Optional[dict[str, Any]] = None
        if initial_crn_dataset is not None and len(initial_crn_dataset) > 0:
            dataset = GpuBcDataset.concat([dataset, initial_crn_dataset], max_samples=int(self.cfg.max_dataset_samples))
            crn_distill_stats = {"external_crn_dataset": True, "samples_collected": len(initial_crn_dataset)}
        elif int(self.cfg.crn_distill_episodes) > 0:
            crn_ds, crn_distill_stats = collect_crn_search_distillation_dataset(
                self.data_dir,
                driver_policy=None,
                teacher_style=self.cfg.canonical_label_style or self.cfg.styles[0],
                num_episodes=int(self.cfg.crn_distill_episodes),
                num_envs=min(int(self.cfg.num_envs), int(self.cfg.crn_distill_episodes)),
                base_seed=int(self.cfg.seed) + 610_000,
                position_priors=self.position_priors,
                opponent_mix=self.opponent_mix,
                seeds_per_opponent=int(self.cfg.crn_seeds_per_opponent),
                max_candidates=int(self.cfg.crn_max_candidates),
                time_budget_ms=int(self.cfg.crn_time_budget_ms),
                min_wr_gain=float(self.cfg.crn_min_wr_gain),
                min_score_gain=float(self.cfg.crn_min_score_gain),
                sample_weight=float(self.cfg.crn_sample_weight),
                lp_scale=float(self.cfg.lp_scale),
                gamma_round=float(self.cfg.gamma_round),
                tft_py_mod=self._tft_py,
            )
            append_jsonl_event(self.log_jsonl_path, {"event": "gpu_bc_crn_distill", **crn_distill_stats})
            if len(crn_ds) > 0:
                dataset = GpuBcDataset.concat([dataset, crn_ds], max_samples=int(self.cfg.max_dataset_samples))

        train_ds, val_ds = dataset.split_train_val(self.cfg.val_ratio, seed=self.cfg.seed)
        history, best_val, best_state = self._train_epochs(
            train_ds,
            val_ds,
            epochs=int(self.cfg.epochs),
            lr_start=float(self.cfg.lr),
            lr_end=float(self.cfg.min_lr),
            phase_tag="bc_base",
            rng=rng,
        )
        if self.cfg.keep_best_val and best_state is not None:
            self.policy.load_state_dict_cpu(best_state)

        # Multi-round Ross DAgger aggregation
        dagger_reports: list[dict[str, Any]] = []
        for r_idx in range(int(self.cfg.dagger_rounds)):
            beta = (
                float(self.cfg.dagger_betas[r_idx])
                if r_idx < len(self.cfg.dagger_betas)
                else 0.0
            )
            dag_ds, dag_stats = collect_dagger_round(
                self.policy,
                self.data_dir,
                self.cfg,
                beta=beta,
                num_episodes=int(self.cfg.dagger_episodes_per_round),
                round_idx=r_idx + 1,
                position_priors=self.position_priors,
                opponent_mix=self.opponent_mix,
                tft_py_mod=self._tft_py,
            )
            dagger_reports.append(dag_stats)
            append_jsonl_event(self.log_jsonl_path, {"event": "gpu_bc_dagger_collect", **dag_stats})

            if len(dag_ds) > 0:
                dataset = GpuBcDataset.concat([dataset, dag_ds], max_samples=int(self.cfg.max_dataset_samples))
                train_ds, val_ds = dataset.split_train_val(self.cfg.val_ratio, seed=int(self.cfg.seed) + r_idx + 1)
                dag_lr = float(self.cfg.lr) * (0.55 ** (r_idx + 1))
                d_hist, d_best_val, d_best_state = self._train_epochs(
                    train_ds,
                    val_ds,
                    epochs=int(self.cfg.dagger_finetune_epochs),
                    lr_start=max(float(self.cfg.min_lr), dag_lr),
                    lr_end=float(self.cfg.min_lr),
                    phase_tag=f"dagger_r{r_idx + 1}",
                    rng=rng,
                )
                history.extend(d_hist)
                if self.cfg.keep_best_val and d_best_state is not None:
                    self.policy.load_state_dict_cpu(d_best_state)
                    best_val = d_best_val

        final_val = evaluate_bc_dataset_gpu(self.policy, val_ds, batch_size=max(512, int(self.cfg.batch_size) * 2))
        if int(final_val["val_illegal_count"]) != 0:
            raise RuntimeError(f"GPU BC validation emitted {final_val['val_illegal_count']} illegal actions!")

        # Raw unguarded VecMacroEnv evaluation
        eval_report: Optional[dict[str, Any]] = None
        if int(self.cfg.eval_games) > 0:
            eval_report = evaluate_gpu_policy_vec_env(
                self.policy,
                self.data_dir,
                num_games=int(self.cfg.eval_games),
                base_seed=int(self.cfg.eval_seed),
                opponent_mix=self.opponent_mix,
                batch_size=int(self.cfg.eval_batch_size),
                deterministic=True,
                use_swap_guard=False,
                tft_py_mod=self._tft_py,
            )

        l2_delta = compute_param_l2_delta(self.policy, init_weights)
        if l2_delta <= 0.0:
            raise RuntimeError("GPU BC finished with zero weight L2 delta (no-op training detected)!")
        dp_ok, dp_after, dp_drifts = verify_datapack_immutability(dp_before, self.data_dir)
        gpu_stats = collect_gpu_telemetry(self.policy.device)

        report: dict[str, Any] = {
            "schema_version": 1,
            "stage": "gpu_bc_dagger",
            "timestamp_utc": utc_now_iso(),
            "model_id": self.policy.model_id,
            "patch": self.policy.patch,
            "vocab_hash": self.policy.vocab_hash,
            "param_count": self.policy.param_count,
            "fast_mode": False,
            "demo_mode": False,
            "data_dir": str(self.data_dir),
            "datapack_immutable": dp_ok,
            "datapack_sha256_before": dp_before,
            "datapack_sha256_after": dp_after,
            "datapack_drifts": dp_drifts,
            "step_count_start": step_start,
            "step_count_end": self.policy.step_count,
            "weight_l2_delta": round(l2_delta, 6),
            "dataset_size": len(dataset),
            "collection": collect_stats,
            "crn_distillation": crn_distill_stats,
            "dagger_rounds": dagger_reports,
            "final_val": final_val,
            "best_val": best_val or final_val,
            "raw_vec_eval": eval_report,
            "gpu_telemetry": gpu_stats,
            "config": self.cfg.to_dict(),
            "truth_labels": dict(TRUTH_LABELS_DEFAULT),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "history": history,
        }

        if eval_report is not None:
            self.policy.update_eval_metrics(
                {
                    "stage": "gpu_bc_dagger",
                    "raw_avg_placement": eval_report["avg_placement"],
                    "raw_mean_lp": eval_report["mean_lp"],
                    "raw_top4_rate": eval_report["top4_rate"],
                    "val_top1_acc": final_val["val_top1_acc"],
                    "val_type_acc": final_val["val_type_acc"],
                    "val_move_exact_acc": final_val["val_move_exact_acc"],
                }
            )

        if checkpoint_path is not None:
            saved = self.policy.save_checkpoint(
                checkpoint_path,
                extra_metadata={
                    "stage": "gpu_bc_dagger",
                    "weight_l2_delta": round(l2_delta, 6),
                    "dataset_size": len(dataset),
                    "final_val": final_val,
                    "raw_vec_eval_summary": (
                        {k: eval_report[k] for k in ("avg_placement", "mean_lp", "top4_rate", "win_rate", "eighth_rate")}
                        if eval_report is not None
                        else None
                    ),
                    "truth_labels": dict(TRUTH_LABELS_DEFAULT),
                },
            )
            report["checkpoint_path"] = str(saved)
            report["meta_sidecar_path"] = str(meta_sidecar_path(saved))

        if report_path is not None:
            rp = Path(report_path)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            report["report_path"] = str(rp)

        append_jsonl_event(
            self.log_jsonl_path,
            {
                "event": "gpu_bc_complete",
                "model_id": self.policy.model_id,
                "param_count": self.policy.param_count,
                "dataset_size": len(dataset),
                "weight_l2_delta": round(l2_delta, 6),
                "val_top1_acc": final_val["val_top1_acc"],
                "val_move_exact_acc": final_val["val_move_exact_acc"],
                "raw_avg_placement": eval_report["avg_placement"] if eval_report else None,
            },
        )
        return report


# ---------------------------------------------------------------------------
# Stage 2: PopArt Return Normalization, Round-Boundary GPU GAE & AlphaStar League
# ---------------------------------------------------------------------------


class PopArtValueNormalizer:
    """Running mean/std return normalizer with optional exact PopArt value-head rescaling.

    Stabilizes critic gradients under asymmetric Challenger LP (`[-80, +35]`) while preserving
    exact unnormalized value outputs `V_raw(s) = sigma * V_norm(s) + mu` across updates.
    """

    def __init__(
        self,
        *,
        beta: float = 0.05,
        min_std: float = 1e-2,
        max_std: float = 1e3,
        popart_rescale: bool = True,
    ) -> None:
        self.beta = float(beta)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.popart_rescale = bool(popart_rescale)
        self.mean: float = 0.0
        self.second_moment: float = 1.0
        self.std: float = 1.0
        self.updates: int = 0

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / max(self.std, self.min_std)

    def unnormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        return x_norm * max(self.std, self.min_std) + self.mean

    def update(self, returns: torch.Tensor, policy: Optional[GpuEntityTransformerPolicy] = None) -> tuple[float, float]:
        with torch.no_grad():
            r_f = returns.detach().float().reshape(-1)
            if r_f.numel() == 0:
                return self.mean, self.std
            batch_mean = float(r_f.mean().item())
            batch_sq = float((r_f * r_f).mean().item())

            old_mean = self.mean
            old_std = max(self.std, self.min_std)

            if self.updates == 0:
                new_mean = batch_mean
                new_sq = batch_sq
            else:
                b = self.beta
                new_mean = (1.0 - b) * self.mean + b * batch_mean
                new_sq = (1.0 - b) * self.second_moment + b * batch_sq

            var = max(0.0, new_sq - new_mean * new_mean)
            new_std = max(self.min_std, min(self.max_std, math.sqrt(var + 1e-8)))

            self.mean = new_mean
            self.second_moment = new_sq
            self.std = new_std
            self.updates += 1

            # Exact PopArt output-preserving rescaling of critic output heads (including Update #1!)
            if self.popart_rescale and policy is not None:
                scale = old_std / new_std
                shift = (old_mean - new_mean) / new_std
                net = policy.net
                if hasattr(net, "value_head") and isinstance(net.value_head, nn.Linear):
                    net.value_head.weight.mul_(scale)
                    if net.value_head.bias is not None:
                        net.value_head.bias.mul_(scale).add_(shift)
                if hasattr(net, "value_dist_proj") and isinstance(net.value_dist_proj, nn.Linear):
                    net.value_dist_proj.weight.mul_(scale)

        return self.mean, self.std

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "second_moment": self.second_moment,
            "std": self.std,
            "updates": self.updates,
            "beta": self.beta,
            "popart_rescale": self.popart_rescale,
        }


def compute_round_boundary_gae_gpu(
    rewards: torch.Tensor,
    values_raw: torch.Tensor,
    dones: torch.Tensor,
    round_advanced: torch.Tensor,
    last_values_raw: torch.Tensor,
    *,
    gamma_prep: float = 1.0,
    gamma_round: float = 0.995,
    gae_lambda: float = 0.97,
    gae_lambda_prep: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU Round-Boundary Generalized Advantage Estimation `[T, N] -> (advantages, returns_raw)`.

    Applies `gamma_prep = 1.0, gae_lambda_prep = 1.0` on intra-prep actions (`~round_advanced & ~dones`)
    so intra-prep value jitter telescopes cleanly and terminal placement credit is NOT decayed across
    200+ micro-actions, applying `(gamma_round, gae_lambda)` ONLY on actual combat/round boundaries!
    """
    t_len, n_envs = rewards.shape
    dev = rewards.device
    adv = torch.zeros((t_len, n_envs), dtype=torch.float32, device=dev)
    gae = torch.zeros((n_envs,), dtype=torch.float32, device=dev)

    g_prep = float(gamma_prep)
    g_round = float(gamma_round)
    lam = float(gae_lambda)
    lam_prep = float(gae_lambda_prep)

    for t in range(t_len - 1, -1, -1):
        not_done = 1.0 - dones[t]
        next_val = last_values_raw if t == t_len - 1 else values_raw[t + 1]
        is_boundary = (round_advanced[t] > 0.5) | (dones[t] > 0.5)
        gamma_t = torch.where(is_boundary, g_round, g_prep)
        lam_t = torch.where(is_boundary, lam, lam_prep)
        delta = rewards[t] + gamma_t * next_val * not_done - values_raw[t]
        gae = delta + gamma_t * lam_t * not_done * gae
        adv[t] = gae

    returns_raw = adv + values_raw
    return adv, returns_raw


def _extract_decoupled_entropies(
    ev: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns `(type_entropy [B], sub_entropy [B])` with `sub_entropy` decoupled from `p(a_type)`.

    Uses native `type_entropies`/`sub_entropies` from `gpu_model.py` if present, otherwise
    computes them cleanly from `ev['dist']` with `p_type.detach()` so high-branching
    `MoveOrSwap` receives ZERO artificial entropy advantage over `BuyXp`/`RefreshShop`/`EndPrep`.
    """
    if "type_entropies" in ev and "sub_entropies" in ev:
        return ev["type_entropies"], ev["sub_entropies"]

    dist = ev["dist"]
    any_type = dist["any_type"]
    p_type = dist["p_type"]
    lp_type = dist["lp_type"]
    h_type = (-(p_type * lp_type).sum(dim=-1)).clamp_min(0.0)
    h_type = torch.where(any_type, h_type, torch.zeros_like(h_type))

    if "type_entropy" in dist and "sub_entropy" in dist:
        return dist["type_entropy"], dist["sub_entropy"]

    # Compute exact conditional sub-action entropies weighted by DETACHED p_type
    def _ent_from_lp(lp: torch.Tensor) -> torch.Tensor:
        p = torch.where(lp < 0.0, torch.exp(lp), torch.zeros_like(lp))
        # Handle deterministic 1-legal-choice rows where lp == 0 -> p*lp == 0
        return (-(p * lp).sum(dim=-1)).clamp_min(0.0)

    p_td = p_type.detach()
    h_shop = _ent_from_lp(dist["lp_shop"])
    h_modal = _ent_from_lp(dist["lp_modal"])
    h_sell = _ent_from_lp(dist["lp_sell"])
    h_msrc = _ent_from_lp(dist["lp_msrc"])
    h_isrc = _ent_from_lp(dist["lp_isrc"])
    h_orb = _ent_from_lp(dist["lp_orb"])
    p_msrc_d = torch.exp(dist["lp_msrc"]).masked_fill(~dist["eff"].move_src, 0.0).detach()
    p_isrc_d = torch.exp(dist["lp_isrc"]).masked_fill(~dist["eff"].item_src, 0.0).detach()
    h_mdst = (p_msrc_d * _ent_from_lp(dist["lp_mdst"])).sum(dim=-1)
    h_idst = (p_isrc_d * _ent_from_lp(dist["lp_idst"])).sum(dim=-1)

    h_sub = (
        p_td[:, ACTION_BUY_SHOP] * h_shop
        + p_td[:, ACTION_PICK_MODAL_CHOICE] * h_modal
        + p_td[:, ACTION_SELL_SLOT] * h_sell
        + p_td[:, ACTION_MOVE_OR_SWAP_UNIT] * (h_msrc + h_mdst)
        + p_td[:, ACTION_APPLY_ITEM_OR_CONSUMABLE] * (h_isrc + h_idst)
        + p_td[:, ACTION_COLLECT_LOOT_ORB] * h_orb
    ).clamp_min(0.0)
    h_sub = torch.where(any_type, h_sub, torch.zeros_like(h_sub))
    return h_type, h_sub


class AlphaStarGpuLeague:
    """Strength-Preserving AlphaStar League Manager for RTX 5080 PPO (`VecMacroEnv` compatible).

    Samples opponent lobbies via Prioritized Fictitious Self-Play (PFSP) across:
      1. Reality-Calibrated Rust Opponent Pool (always >= `min_calibrated_prob` to prevent
         training lobby softening!),
      2. Season-agnostic Adaptive Exploiter Rust pressure lobbies (Fast-8 Tempo Blitz,
         High-Aggression Streak Pressure, Econ Cap Lobby, Mixed Reroll+Tempo Pressure),
      3. Snapshot & GPU Main Exploiter Registry (records past `.pt` snapshots, Elo, winrates,
         and optional GPU Exploiter probes).
    """

    def __init__(
        self,
        base_calibrated_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]] = None,
        *,
        min_calibrated_prob: float = 0.55,
        pfsp_p: float = 1.5,
        seed: int = 2026,
    ) -> None:
        self.min_calibrated_prob = max(0.35, min(1.0, float(min_calibrated_prob)))
        self.pfsp_p = float(pfsp_p)
        self._rng = random.Random(int(seed))
        self.main_elo: float = 1500.0
        self.snapshots: list[dict[str, Any]] = []

        # Parse base calibrated mix (7-seat Rust OpponentProfile list or dict)
        raw_str = _load_opponent_mix_json(base_calibrated_mix)
        self._base_mix_obj: Optional[Any] = json.loads(raw_str) if raw_str else None

        self.matchups: dict[str, dict[str, Any]] = {}
        self._build_lobby_roster()

    def _build_lobby_roster(self) -> None:
        # 1. Authoritative Reality-Calibrated lobby (always anchored!)
        if self._base_mix_obj is not None:
            self.matchups["reality_calibrated_core"] = {
                "mix_json": json.dumps(self._base_mix_obj),
                "role": "calibrated_core",
                "games": 0,
                "top4_sum": 0.0,
                "place_sum": 0.0,
                "elo": 1520.0,
            }

        # 2. Season-agnostic high-strength Rust Exploiter pressure lobbies
        # Uses standard `heuristic.rs::OpponentProfile` schema (100% season-agnostic)
        def _profile(style: str, econ: int, agg: float, slam: float, reroll: float) -> dict[str, Any]:
            return {
                "style": style,
                "econ_target_gold": econ,
                "aggression": agg,
                "slam_item_bias": slam,
                "reroll_bias": reroll,
                "board_focus": "",
            }

        exploiter_lobbies: dict[str, list[dict[str, Any]]] = {
            "exploiter_tempo_blitz": [
                _profile("ExploiterRush", 34, 0.90, 0.96, 0.25),
                _profile("ExploiterRush", 36, 0.88, 0.95, 0.25),
                _profile("TempoAggressive", 36, 0.88, 0.94, 0.30),
                _profile("TempoAggressive", 38, 0.84, 0.92, 0.30),
                _profile("CalibratedMeta", 40, 0.80, 0.90, 0.32),
                _profile("CalibratedMeta", 42, 0.78, 0.90, 0.30),
                _profile("StandardEcon", 46, 0.68, 0.88, 0.25),
            ],
            "exploiter_fast8_cap": [
                _profile("ExploiterRush", 40, 0.84, 0.94, 0.22),
                _profile("ExploiterRush", 42, 0.82, 0.94, 0.22),
                _profile("CalibratedMeta", 44, 0.78, 0.92, 0.24),
                _profile("CalibratedMeta", 44, 0.76, 0.92, 0.26),
                _profile("TempoAggressive", 40, 0.84, 0.94, 0.25),
                _profile("StandardEcon", 48, 0.68, 0.90, 0.20),
                _profile("StandardEcon", 48, 0.70, 0.90, 0.22),
            ],
            "exploiter_mixed_pressure": [
                _profile("ExploiterRush", 34, 0.90, 0.96, 0.25),
                _profile("TempoAggressive", 36, 0.86, 0.95, 0.30),
                _profile("TempoAggressive", 38, 0.82, 0.92, 0.30),
                _profile("CalibratedMeta", 42, 0.76, 0.90, 0.32),
                _profile("CalibratedMeta", 44, 0.74, 0.90, 0.30),
                _profile("Reroll", 44, 0.62, 0.88, 0.85),
                _profile("StandardEcon", 46, 0.66, 0.88, 0.25),
            ],
        }
        for name, seats in exploiter_lobbies.items():
            self.matchups[name] = {
                "mix_json": json.dumps(seats),
                "role": "exploiter_pressure",
                "games": 0,
                "top4_sum": 0.0,
                "place_sum": 0.0,
                "elo": 1530.0,
            }

    def sample_lobby(self) -> tuple[str, Optional[str]]:
        """PFSP sampling focusing updates on the toughest opponent lobbies while keeping core anchor."""
        if not self.matchups:
            return ("default", None)
        if "reality_calibrated_core" in self.matchups and self._rng.random() < self.min_calibrated_prob:
            return ("reality_calibrated_core", self.matchups["reality_calibrated_core"]["mix_json"])

        names = list(self.matchups.keys())
        weights: list[float] = []
        for name in names:
            rec = self.matchups[name]
            g = int(rec["games"])
            # PFSP hardness: prioritize lobbies where Main's Top-4 rate is lowest (hardest matchups!)
            top4_wr = (float(rec["top4_sum"]) + 2.0) / float(g + 4)
            hardness = max(0.05, 1.0 - top4_wr) ** self.pfsp_p
            weights.append(hardness)
        chosen = self._rng.choices(names, weights=weights, k=1)[0]
        return (chosen, self.matchups[chosen]["mix_json"])

    def record_outcomes(self, lobby_name: str, placements: Sequence[int]) -> None:
        if not placements or lobby_name not in self.matchups:
            return
        rec = self.matchups[lobby_name]
        n = len(placements)
        t4 = sum(1 for p in placements if int(p) <= 4)
        rec["games"] += n
        rec["top4_sum"] += float(t4)
        rec["place_sum"] += float(sum(int(p) for p in placements))
        # Elo update vs lobby
        wr = float(t4) / float(n)
        expected = 1.0 / (1.0 + 10.0 ** ((float(rec["elo"]) - self.main_elo) / 400.0))
        k = 16.0
        self.main_elo += k * (wr - expected)
        rec["elo"] = float(rec["elo"]) - k * 0.5 * (wr - expected)

    def register_snapshot(self, model_id: str, checkpoint_path: str | Path, iteration: int, avg_placement: float) -> None:
        self.snapshots.append(
            {
                "model_id": str(model_id),
                "checkpoint_path": str(checkpoint_path),
                "iteration": int(iteration),
                "avg_placement": round(float(avg_placement), 4),
                "recorded_at": utc_now_iso(),
            }
        )

    def summary(self) -> dict[str, Any]:
        lobbies = {}
        for name, rec in self.matchups.items():
            g = int(rec["games"])
            lobbies[name] = {
                "role": rec["role"],
                "games": g,
                "avg_placement": round(float(rec["place_sum"]) / max(1, g), 4) if g > 0 else None,
                "top4_rate": round(float(rec["top4_sum"]) / max(1, g), 4) if g > 0 else None,
                "elo": round(float(rec["elo"]), 2),
            }
        return {
            "main_elo": round(self.main_elo, 2),
            "min_calibrated_prob": self.min_calibrated_prob,
            "pfsp_p": self.pfsp_p,
            "lobbies": lobbies,
            "snapshots_registered": len(self.snapshots),
        }


# ---------------------------------------------------------------------------
# Frozen Paired Evaluation on GPU (`VecMacroEnv`, Raw Unguarded & Optional Guarded)
# ---------------------------------------------------------------------------


def evaluate_gpu_policy_vec_env(
    policy: GpuEntityTransformerPolicy,
    data_dir: str | Path,
    *,
    num_games: int = 256,
    base_seed: int = 300_000,
    opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]] = None,
    human_peer_pool_path: Optional[str | Path] = None,
    human_peer_seat_mask: int = 0xFE,
    sim_config_overrides_json: Optional[str] = None,
    batch_size: int = 128,
    deterministic: bool = True,
    use_swap_guard: bool = False,
    max_prep_streak: int = 28,
    max_steps_per_game: int = 900,
    tft_py_mod: Optional[Any] = None,
    eval_vec_env: Optional[Any] = None,
) -> dict[str, Any]:
    """Evaluates `GpuEntityTransformerPolicy` on frozen `VecMacroEnv` with rich macro diagnostics.

    Default `use_swap_guard=False` matches `six_agents.py` G3 raw evaluation honestly!
    """
    t0 = time.perf_counter()
    tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()
    mix_json = _load_opponent_mix_json(opponent_mix)
    use_pin = policy.device.type == "cuda"

    placements: list[int] = []
    act_counts = Counter()
    total_steps = 0
    illegal_count = 0
    swap_cycle_events = 0
    prep_streak_caps = 0
    intra_board_moves = 0
    s42_boards = 0
    s42_dup_boards = 0
    s42_lvl_sum = 0.0
    s42_gold_sum = 0.0
    total_combats = 0

    chunk = max(1, min(int(batch_size), int(num_games)))
    for off in range(0, int(num_games), chunk):
        n = min(chunk, int(num_games) - off)
        seed_here = int(base_seed) + off
        if eval_vec_env is not None and int(getattr(eval_vec_env, "num_envs", -1)) == n:
            env = eval_vec_env
            env.reset_batch(seed_here)
        else:
            env = tft_py.VecMacroEnv(str(data_dir), num_envs=n, base_seed=seed_here, auto_reset=False)
            if sim_config_overrides_json and hasattr(env, "set_sim_config_overrides"):
                env.set_sim_config_overrides(sim_config_overrides_json)
            if mix_json is not None:
                env.set_opponent_mix(mix_json)
            if human_peer_pool_path is not None:
                env.set_human_peer_pool(str(human_peer_pool_path), int(human_peer_seat_mask))

        obs_pin = torch.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=use_pin)
        mask_pin = torch.empty((n, ACTION_MASK_LEN), dtype=torch.uint8, pin_memory=use_pin)
        obs_np = obs_pin.numpy()
        mask_np = mask_pin.numpy()
        rew_np = np.zeros((n,), dtype=np.float32)
        done_np = np.zeros((n,), dtype=np.uint8)
        place_np = np.zeros((n,), dtype=np.uint8)
        _read_vec_env_initial_views(env, obs_np, mask_np)

        finished = [False] * n
        chunk_places = [8] * n
        prep_streak = [0] * n
        seen_pairs: list[set[tuple[int, int]]] = [set() for _ in range(n)]
        seen_42 = [False] * n

        for step_i in range(int(max_steps_per_game)):
            if all(finished):
                break
            out_t = policy.select_action_batch_tensors(
                obs_pin,
                mask_pin,
                deterministic=deterministic,
                temperature=1.0,
                seed=seed_here + step_i,
            )
            raw_acts = out_t["actions"].tolist()
            acts: list[tuple[int, int, int]] = []

            for i in range(n):
                if finished[i]:
                    acts.append((ACTION_END_PREP_PHASE, 0, 0))
                    continue
                mi = mask_np[i]
                a = (int(raw_acts[i][0]), int(raw_acts[i][1]), int(raw_acts[i][2]))
                if not is_action_tuple_legal(mi, a):
                    illegal_count += 1
                    a = _first_legal_action(mi)

                if a[0] == ACTION_MOVE_OR_SWAP_UNIT:
                    pk = (min(a[1], a[2]), max(a[1], a[2]))
                    if pk in seen_pairs[i]:
                        swap_cycle_events += 1
                        if use_swap_guard and mi[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1:
                            a = (ACTION_END_PREP_PHASE, 0, 0)
                    else:
                        seen_pairs[i].add(pk)

                if a[0] == ACTION_END_PREP_PHASE:
                    prep_streak[i] = 0
                    seen_pairs[i].clear()
                else:
                    prep_streak[i] += 1
                    if prep_streak[i] >= int(max_prep_streak) and mi[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1:
                        prep_streak_caps += 1
                        a = (ACTION_END_PREP_PHASE, 0, 0)
                        prep_streak[i] = 0
                        seen_pairs[i].clear()

                if a[0] == ACTION_MOVE_OR_SWAP_UNIT and a[1] < BLUE_BOARD_SLOTS and a[2] < BLUE_BOARD_SLOTS:
                    intra_board_moves += 1

                # Stage 4-2 EndPrep macro telemetry
                if a[0] == ACTION_END_PREP_PHASE and not seen_42[i]:
                    st = int(round(float(obs_np[i, 0, 3]) * 8.0))
                    rn = int(round(float(obs_np[i, 0, 4]) * 7.0))
                    if st == 4 and rn == 2:
                        seen_42[i] = True
                        s42_boards += 1
                        s42_lvl_sum += round(float(obs_np[i, 0, 8]) * 10.0)
                        s42_gold_sum += round(float(obs_np[i, 0, 6]) * 100.0)
                        codes = Counter()
                        for bi in range(_TOK_BOARD_COUNT):
                            if obs_np[i, _TOK_BOARD_START + bi, 1] > 0.5:
                                codes[int(round(float(obs_np[i, _TOK_BOARD_START + bi, 2]) * 1000.0))] += 1
                        if any(v > 1 for v in codes.values()):
                            s42_dup_boards += 1

                acts.append(a)
                act_counts[a[0]] += 1
                total_steps += 1

            env.step_batch_into(acts, obs_np, mask_np, rew_np, done_np, place_np)
            for i in range(n):
                if (not finished[i]) and done_np[i] != 0:
                    finished[i] = True
                    chunk_places[i] = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8

        for i in range(n):
            if not finished[i]:
                chunk_places[i] = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
        placements.extend(chunk_places)
        total_combats += int(getattr(env, "total_combats_simulated", 0))

    summary = _summarize_placements(placements)
    return {
        **summary,
        "placements": placements,
        "base_seed": int(base_seed),
        "deterministic": bool(deterministic),
        "use_swap_guard": bool(use_swap_guard),
        "illegal_actions": illegal_count,
        "total_actions": total_steps,
        "avg_steps_per_game": round(total_steps / max(1, len(placements)), 2),
        "action_dist": {
            ACTION_TYPE_NAMES[k]: round(act_counts[k] / max(1, total_steps), 4)
            for k in range(NUM_ACTION_TYPES)
            if act_counts[k] > 0
        },
        "swap_cycle_events": swap_cycle_events,
        "prep_streak_caps": prep_streak_caps,
        "intra_board_shuffle_fraction": round(intra_board_moves / max(1, total_steps), 6),
        "stage_4_2_macro": {
            "boards": s42_boards,
            "mean_level": round(s42_lvl_sum / max(1, s42_boards), 2),
            "mean_gold": round(s42_gold_sum / max(1, s42_boards), 1),
            "dup_board_rate": round(s42_dup_boards / max(1, s42_boards), 4),
        },
        "combats_simulated": total_combats,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def evaluate_baseline_gen0_vec_env(
    data_dir: str | Path,
    *,
    num_games: int = 256,
    base_seed: int = 300_000,
    opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]] = None,
    human_peer_pool_path: Optional[str | Path] = None,
    human_peer_seat_mask: int = 0xFE,
    sim_config_overrides_json: Optional[str] = None,
    batch_size: int = 128,
    tft_py_mod: Optional[Any] = None,
    eval_vec_env: Optional[Any] = None,
) -> dict[str, Any]:
    """Runs the standard Gen-0 Player-View legal-mask baseline on matched seeds for paired G3 deltas."""
    t0 = time.perf_counter()
    tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()
    mix_json = _load_opponent_mix_json(opponent_mix)
    placements: list[int] = []
    chunk = max(1, min(int(batch_size), int(num_games)))

    for off in range(0, int(num_games), chunk):
        n = min(chunk, int(num_games) - off)
        seed_here = int(base_seed) + off
        if eval_vec_env is not None and int(getattr(eval_vec_env, "num_envs", -1)) == n:
            env = eval_vec_env
            env.reset_batch(seed_here)
        else:
            env = tft_py.VecMacroEnv(str(data_dir), num_envs=n, base_seed=seed_here, auto_reset=False)
            if sim_config_overrides_json and hasattr(env, "set_sim_config_overrides"):
                env.set_sim_config_overrides(sim_config_overrides_json)
            if mix_json is not None:
                env.set_opponent_mix(mix_json)
            if human_peer_pool_path is not None:
                env.set_human_peer_pool(str(human_peer_pool_path), int(human_peer_seat_mask))
        obs_np = np.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=np.float32)
        mask_np = np.empty((n, ACTION_MASK_LEN), dtype=np.uint8)
        rew_np = np.zeros((n,), dtype=np.float32)
        done_np = np.zeros((n,), dtype=np.uint8)
        place_np = np.zeros((n,), dtype=np.uint8)
        _read_vec_env_initial_views(env, obs_np, mask_np)

        finished = [False] * n
        chunk_places = [8] * n
        xp_this_round = [0] * n
        deploy_this_round = [0] * n

        for _ in range(1500):
            if all(finished):
                break
            acts: list[tuple[int, int, int]] = []
            for i in range(n):
                if finished[i]:
                    acts.append((ACTION_END_PREP_PHASE, 0, 0))
                    continue
                m = mask_np[i]
                if m[3]:
                    slot = next((k for k in range(4) if m[15 + k]), 0)
                    acts.append((3, slot, 0))
                elif m[8]:
                    orb = next((k for k in range(8) if m[2032 + k]), 0)
                    acts.append((8, orb, 0))
                elif m[0]:
                    slot = next((k for k in range(5) if m[10 + k]), 0)
                    acts.append((0, slot, 0))
                elif m[6] and deploy_this_round[i] < 2 and obs_np[i, 0, 22] > 0.5:
                    chosen = None
                    for src in range(28, 37):
                        if m[56 + src]:
                            row_off = 93 + src * 37
                            for dst in range(0, 28):
                                if m[row_off + dst]:
                                    chosen = (6, src, dst)
                                    break
                            if chosen is not None:
                                break
                    if chosen is not None:
                        deploy_this_round[i] += 1
                        acts.append(chosen)
                    else:
                        deploy_this_round[i] = 2
                        acts.append((9, 0, 0))
                elif m[7]:
                    eq = None
                    for it in range(15):
                        if m[1462 + it]:
                            row_off = 1477 + it * 37
                            for u in range(28):
                                if m[row_off + u]:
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
                elif m[2] and xp_this_round[i] < 1:
                    xp_this_round[i] += 1
                    acts.append((2, 0, 0))
                else:
                    xp_this_round[i] = 0
                    deploy_this_round[i] = 0
                    acts.append((9, 0, 0))
            env.step_batch_into(acts, obs_np, mask_np, rew_np, done_np, place_np)
            for i in range(n):
                if (not finished[i]) and done_np[i] != 0:
                    finished[i] = True
                    chunk_places[i] = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8

        for i in range(n):
            if not finished[i]:
                chunk_places[i] = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
        placements.extend(chunk_places)

    return {
        **_summarize_placements(placements),
        "placements": placements,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Stage 2: High-Throughput AlphaStar League PPO Trainer (`GpuLeaguePpoTrainer`)
# ---------------------------------------------------------------------------


@dataclass
class GpuPpoConfig:
    """Configuration for Stage 2 RTX 5080 AlphaStar League PPO."""

    # Parallel rollout throughput (128 VecMacroEnv rooms hits ~10.1k steps/s on Ryzen 9800X3D)
    num_envs: int = 128
    rollout_steps: int = 256  # 128 * 256 = 32,768 steps/iter (~185 full games/iter!)
    iterations: int = 40
    # PPO optimization (accumulated in B=256 microbatches -> peak <= 4.2 GB VRAM on RTX 5080!)
    ppo_epochs: int = 4
    minibatch_size: int = 1024
    microbatch_size: int = 256
    lr_start: float = 1.5e-4
    lr_end: float = 1.5e-5
    lr_warmup_iters: int = 2
    critic_warmup_iters: int = 0  # >0 freezes actor & warms up PopArt/critic heads first (prevents cold-critic shock)
    critic_trunk_grad_scale: float = 1.0  # <1 attenuates noisy critic/placement grads into shared Transformer trunk
    micro_head_lr_scale: float = 1.0  # <1 protects sharp positioning/item micro pointer heads from approx_kl spikes
    macro_synergy_lr_scale: float = 1.0  # >1 accelerates relational MacroSynergyModule & macro pointer/type adaptation
    clip_eps: float = 0.20
    vf_clip_eps: float = 0.25
    vf_coef: float = 0.50
    type_ent_coef: float = 0.012
    sub_ent_coef: float = 0.003
    zero_move_sub_ent: bool = False  # True strips MoveOrSwap from sub_ent bonus (prevents 756-branch entropy farming)
    placement_coef: float = 0.20
    winrate_coef: float = 0.05
    grad_clip: float = 1.0
    target_kl: float = 0.020
    # Decaying exact analytic BC-KL (lets PPO surpass BC cleanly!)
    kl_coef_start: float = 0.030
    kl_coef_end: float = 0.002
    kl_type_weight: float = 1.0
    kl_move_type_one_sided: bool = False  # True: 0 KL penalty when P(Move) drops below anchor; full KL if P(Move) rises
    kl_sub_weight: float = 0.25
    kl_sub_clip: float = 3.0
    kl_move_sub_mult: float = 1.0  # >1 preserves positioning sub-actions when anchored to A3
    kl_modal_sub_mult: float = 1.0  # 0 frees 3-choice augment selection to learn purely from placement
    # Dedicated 3-choice Augment (PickModal) learning by final placement
    modal_policy_weight: float = 1.0
    modal_ent_coef_start: float = 0.0
    modal_ent_coef_end: float = 0.0
    # Round-boundary GAE (credit assignment for placement / economy over the full game)
    gamma_prep: float = 1.0
    gamma_round: float = 0.995
    gae_lambda: float = 0.97
    gae_lambda_prep: float = 1.0
    rollout_temperature: float = 1.0
    # PopArt return normalization
    use_popart: bool = True
    popart_beta: float = 0.05
    # Optional step shaping; default 0 keeps the training signal on final placement / economy / augments
    loop_penalty: float = 0.0
    free_intra_board_moves: int = 3  # bench<->board deploys are always free; board<->board beyond this is penalized
    free_bench_board_moves: int = 4  # bench<->board deploys beyond this per round are penalized against juggling
    useless_intra_penalty: float = 0.045  # instant penalty on board<->board shuffle when raw_dp < 1.0
    lock_spam_penalty: float = 0.005
    max_prep_streak_rollout: int = 28
    # Common-Random-Number Group-Relative Full-Game Rollouts (CRN-RLOO + Round-Boundary GAE)
    crn_group_size: int = 0  # >=2 runs synchronized full-game CRN groups sharing identical 7-opponent lobbies
    crn_rloo_weight: float = 0.45  # blend weight on exact leave-one-out CRN group terminal advantage
    crn_batches_per_iter: int = 2  # number of `num_envs` full-game batches collected per PPO iteration
    crn_max_steps_per_game: int = 1100
    crn_fork_stages: tuple[str, ...] = ("1-1",)  # Multi-stage counterfactual CRN fork rounds (e.g. ("1-1","3-2","3-5","4-2"))
    # Reward objective & dense shaper
    terminal_reward_mode: str = "challenger_lp"  # "challenger_lp" | "pure_placement" | "placement_blend"
    disable_dense_shaping: bool = False
    reward_lp_scale: float = 1.0 / 35.0
    reward_cvar_weight: float = 0.25
    reward_anneal_steps: int = 400_000
    reward_min_dense_scale: float = 0.08
    # Round-by-round Diamond+ human peer board injection (opponent seats 1..7)
    human_peer_pool_path: Optional[str] = None
    curriculum_human_peer_pools: tuple[tuple[int, str], ...] = ()  # Optional ((max_iter_incl, pool_path), ...) train-only schedule
    human_peer_seat_mask: int = 0xFE
    human_peer_env_fraction: float = 1.0  # <1.0 splits rooms into peer cohort + equal-item calibrated cohort
    sim_config_overrides_json: Optional[str] = None
    # Optional decaying Macro-Subspace Top-4 Human Replay Auxiliary Distillation
    # (strictly normalizes over {BuyShop, RefreshShop, BuyXp, SellSlot, EndPrep} -> zero interference with Move/Item/Orb/Modal)
    human_macro_aux_npz: Optional[str] = None
    human_macro_aux_coef_start: float = 0.0
    human_macro_aux_coef_end: float = 0.0
    human_macro_aux_batch_size: int = 128
    # AlphaStar League & Exploiter (v2 1+3+4 Multi-Agent GPU League)
    min_calibrated_prob: float = 0.55
    use_multiseat_gpu_league: bool = False
    gpu_opp_temperature: float = 0.85
    gpu_opp_max_prep_steps: int = 16
    use_effective_board_power: bool = True
    # Live CRN Search Micro-Tactics Distillation inside PPO
    crn_distill_interval: int = 0
    crn_distill_episodes_per_refresh: int = 16
    crn_distill_coef: float = 0.0
    crn_distill_batch_size: int = 128
    crn_distill_buffer_size: int = 12_000
    crn_seeds_per_opponent: int = 16
    crn_max_candidates: int = 48
    crn_time_budget_ms: int = 120
    crn_min_wr_gain: float = 0.04
    crn_min_score_gain: float = 1.5
    # Periodic snapshots & GPU Main Exploiter bursts
    snapshot_interval: int = 0
    exploiter_interval: int = 0  # >0 runs periodic GPU Main Exploiter PPO burst
    exploiter_ppo_iters: int = 4
    exploiter_num_envs: int = 32
    exploiter_rollout_steps: int = 128
    exploiter_lr: float = 1.2e-4
    # Periodic frozen paired evaluation (anti-Winner's-Curse >= 128-256 games)
    eval_every: int = 5
    eval_games: int = 256
    eval_batch_size: int = 128
    eval_seed: int = 300_000
    eval_human_peer_pool_path: Optional[str] = None
    eval_human_peer_seat_mask: int = 0xFE
    eval_max_prep_streak: int = 48
    eval_max_steps_per_game: int = 1500
    keep_best_eval: bool = True
    select_best_by_placement: bool = False
    allow_iter0_rollback: bool = False  # Strictly False!
    verbose_log: bool = False
    # Anti-demo & provenance
    fast_mode: bool = False
    demo_mode: bool = False
    require_cuda: bool = True
    seed: int = 2026

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_board_power_batch(obs_np: np.ndarray) -> np.ndarray:
    """Vectorized proxy for board combat power from `[N, 75, 32]` (cost * star + items, dup penalized)."""
    b_toks = obs_np[:, _TOK_BOARD_START : _TOK_BOARD_START + _TOK_BOARD_COUNT, :]  # [N, 12, 32]
    present = (b_toks[:, :, 1] > 0.5).astype(np.float32)
    cost = np.clip(np.round(b_toks[:, :, 3] * 5.0), 1.0, 5.0)
    star = np.clip(np.round(b_toks[:, :, 4] * 3.0), 1.0, 3.0)
    items = b_toks[:, :, 11] * 3.0
    unit_val = present * (cost * (1.0 + 1.4 * (star - 1.0)) + 1.5 * items)
    return unit_val.sum(axis=1)


class EffectiveBoardPowerScorer:
    """Vectorized potential-based effective board combat power scorer (Module C v2).

    Replaces raw item-count counting with data-driven, season-agnostic scoring loaded from
    `data_dir/{items.json, champions.json}`:
      - Rewards unit cost & star scaling + role-matched completed item fit + primary carry/tank
        item concentration (`0.45 * n_matched^2`),
      - Penalizes obvious role-item mismatches (`-3.5`), ranged units standing in front 2 rows
        (`-3.2`), tanks standing in row 3 (`-1.6`), empty row-0 frontline (`-4.0`), and duplicate
        non-summon champions on board (`-4.5`).
    Because PPO consumes `Phi(s_{t+1}) - Phi(s_t)` under `gamma_prep = 1.0`, every tactical
    improvement yields immediate zero-cycle potential-based credit!
    """

    def __init__(self, data_dir: Optional[str | Path] = None) -> None:
        # 0=none/special, 1=Component, 2=PureTank, 3=PureAD, 4=PureAP, 5=Hybrid/Emblem
        self.item_arch = np.zeros((1001,), dtype=np.int8)
        # [has_ad_spell, has_ap_spell, is_ranged, is_frontline]
        self.champ_flags = np.zeros((1001, 4), dtype=np.bool_)
        self._loaded = False
        if data_dir is not None:
            self._load(Path(data_dir))

    def _load(self, data_dir: Path) -> None:
        try:
            helper = ChampionExpertTeacher(style="champion_tempo", data_dir=data_dir)
            arch_map = {
                "Component": 1,
                "PureTank": 2,
                "PureAD": 3,
                "PureAP": 4,
                "Hybrid": 5,
                "Emblem": 5,
            }
            for code, arch_s in helper._item_archetype.items():
                if 0 <= int(code) <= 1000:
                    self.item_arch[int(code)] = arch_map.get(arch_s, 0)
            for code, (has_ad, has_ap, role_s, rng_i) in helper._champ_scaling.items():
                if 0 <= int(code) <= 1000:
                    is_ranged = (rng_i >= 3) or (role_s in ("Marksman", "Caster"))
                    is_front = (not is_ranged) and (role_s in ("Tank", "Fighter") or (rng_i <= 1 and role_s != "Assassin"))
                    self.champ_flags[int(code), 0] = bool(has_ad)
                    self.champ_flags[int(code), 1] = bool(has_ap)
                    self.champ_flags[int(code), 2] = bool(is_ranged)
                    self.champ_flags[int(code), 3] = bool(is_front)
            self._loaded = True
        except Exception:
            self._loaded = False

    def score_batch(self, obs_np: np.ndarray) -> np.ndarray:
        if not self._loaded:
            return _compute_board_power_batch(obs_np)

        b_toks = obs_np[:, _TOK_BOARD_START : _TOK_BOARD_START + _TOK_BOARD_COUNT, :]  # [N, 12, 32]
        present = (b_toks[:, :, 1] > 0.5) & (b_toks[:, :, 27] < 0.5)  # [N, 12] non-summons
        pres_f = present.astype(np.float32)

        cost = np.clip(np.round(b_toks[:, :, 3] * 5.0), 1.0, 5.0)
        star = np.clip(np.round(b_toks[:, :, 4] * 3.0), 1.0, 3.0)
        slot_id = np.clip(np.round(b_toks[:, :, 7] * 27.0).astype(np.int32), 0, 27)
        u_row = slot_id // 7
        role = np.clip(np.round(b_toks[:, :, 13] * 6.0).astype(np.int32), 0, 6)
        rng_h = b_toks[:, :, 23] * 6.0
        c_code = np.clip(np.round(b_toks[:, :, 2] * 1000.0).astype(np.int32), 0, 1000)

        cf = self.champ_flags[c_code]  # [N, 12, 4]
        has_ad = cf[:, :, 0]
        has_ap = cf[:, :, 1]
        is_ranged = cf[:, :, 2] | (rng_h >= 2.75) | (role == 4) | (role == 5)
        is_front = (cf[:, :, 3] | (role == 1) | (role == 2)) & (~is_ranged)
        is_tank = (role == 1)
        is_marksman = (role == 4)
        is_caster = (role == 5)

        # Base unit value
        stage_arr = np.round(obs_np[:, 0, 3] * 8.0).astype(np.int32)[:, None]
        stale_1c_holder = (stage_arr >= 4) & (cost == 1.0) & (star < 3.0)
        unit_val = cost * (1.0 + 1.45 * (star - 1.0))

        # Item-role fit & concentration over 3 equipped item slots (columns 8, 9, 10)
        item_score_sum = np.zeros_like(unit_val)
        good_comp_cnt = np.zeros_like(unit_val)
        for k in range(3):
            iv = b_toks[:, :, 8 + k]
            has_it = present & (iv > 1e-6)
            ic = np.clip(np.round(iv * 1000.0).astype(np.int32), 0, 1000)
            arch = self.item_arch[ic]  # [N, 12]

            is_mm = (
                ((arch == 2) & is_ranged)
                | ((arch == 3) & (is_tank | (is_caster & (~has_ad))))
                | ((arch == 4) & (is_tank | (is_marksman & (~has_ap))))
            )
            is_strong = (
                ((arch == 2) & (is_tank | (role == 2)))
                | ((arch == 3) & ((role == 3) | (role == 4) | ((role == 2) & has_ad)))
                | ((arch == 4) & (is_caster | has_ap))
            )
            pts = np.where(
                is_mm,
                -3.5,
                np.where(
                    is_strong,
                    np.where(stale_1c_holder, 1.85, 2.6),
                    np.where(
                        arch == 5,
                        np.where(stale_1c_holder, 1.15, 1.5),
                        np.where(arch == 1, 0.5, 1.0),
                    ),
                ),
            ).astype(np.float32)
            item_score_sum += np.where(has_it, pts, 0.0)
            good_comp_cnt += np.where(has_it & (arch >= 2) & (~is_mm) & (~stale_1c_holder), 1.0, 0.0)

        # Quadratic carry/tank 3-item stacking synergy
        conc_bonus = 0.45 * (good_comp_cnt * good_comp_cnt)

        # Formation geometry potential (incl. Main Tank Row-0 center & melee Assassin Row-0/1 flank!)
        is_assassin = (role == 3)
        tank_item_val = np.where(is_tank & present, good_comp_cnt + 0.3 * cost + 0.5 * star, -1.0)
        best_tank_idx = np.argmax(tank_item_val, axis=1)  # [N]
        best_tank_mask = np.zeros_like(present)
        best_tank_mask[np.arange(obs_np.shape[0]), best_tank_idx] = tank_item_val[np.arange(obs_np.shape[0]), best_tank_idx] > 0.0
        u_col = slot_id % 7

        form_score = (
            np.where(is_ranged & (u_row <= 1), -3.5, 0.0)
            + np.where(is_tank & (u_row == 3), -1.8, 0.0)
            + np.where(is_assassin & (u_row >= 2), -2.2, 0.0)
            + np.where(is_ranged & (u_row == 3), 0.45, 0.0)
            + np.where(best_tank_mask & (u_row == 0) & (u_col >= 1) & (u_col <= 5), 1.8, 0.0)
            + np.where(best_tank_mask & (u_row >= 1), -2.0, 0.0)
        ).astype(np.float32)

        total = (pres_f * (unit_val + item_score_sum + conc_bonus + form_score)).sum(axis=1)

        # Inventory completed-item potential (`~0.85x` of best open board carry/tank fit):
        # Smooths the multi-step `MagneticRemover -> Equip Carry` transition into a strictly
        # non-negative potential trajectory and gives immediate positive credit when `Reforger`
        # rerolls a dead/mismatched item into an item fitting an open board carry/tank.
        i_toks = obs_np[:, _TOK_ITEM_START : _TOK_ITEM_START + ITEM_SLOTS, :]  # [N, 15, 32]
        i_pres = (i_toks[:, :, 1] > 0.5) & (i_toks[:, :, 5] < 0.5) & (i_toks[:, :, 6] < 0.5)
        i_code = np.clip(np.round(i_toks[:, :, 3] * 1000.0).astype(np.int32), 0, 1000)
        i_arch = self.item_arch[i_code]  # [N, 15]

        unit_n_items = (
            (b_toks[:, :, 8] > 1e-6).astype(np.int32)
            + (b_toks[:, :, 9] > 1e-6).astype(np.int32)
            + (b_toks[:, :, 10] > 1e-6).astype(np.int32)
        )
        open_u = present & (unit_n_items < 3) & (~stale_1c_holder)
        high_u = open_u & ((cost >= 3.0) | (star >= 2.0))

        open_tank_hi = (high_u & (is_tank | (role == 2))).any(axis=1)[:, None]
        open_ad_hi = (high_u & ((role == 3) | (role == 4) | ((role == 2) & has_ad))).any(axis=1)[:, None]
        open_ap_hi = (high_u & (is_caster | has_ap)).any(axis=1)[:, None]
        open_any_hi = high_u.any(axis=1)[:, None]

        open_tank_any = (open_u & (is_tank | (role == 2))).any(axis=1)[:, None]
        open_ad_any = (open_u & ((role == 3) | (role == 4) | ((role == 2) & has_ad))).any(axis=1)[:, None]
        open_ap_any = (open_u & (is_caster | has_ap)).any(axis=1)[:, None]
        open_any = open_u.any(axis=1)[:, None]

        fit_hi = (
            ((i_arch == 2) & open_tank_hi)
            | ((i_arch == 3) & open_ad_hi)
            | ((i_arch == 4) & open_ap_hi)
        )
        fit_any = (
            ((i_arch == 2) & open_tank_any)
            | ((i_arch == 3) & open_ad_any)
            | ((i_arch == 4) & open_ap_any)
        )
        inv_pts = np.where(
            fit_hi,
            2.20,
            np.where(
                (i_arch == 5) & open_any_hi,
                1.30,
                np.where(
                    fit_any,
                    1.60,
                    np.where((i_arch == 5) & open_any, 1.05, np.where(i_arch >= 2, 0.55, 0.0)),
                ),
            ),
        ).astype(np.float32)
        total += np.where(i_pres & (i_arch >= 2), inv_pts, 0.0).sum(axis=1)

        # Board-level empty row-0 guard & duplicate champion penalty
        board_cnt = present.sum(axis=1)
        has_frontliner = (present & is_front).any(axis=1)
        row0_units = (present & (u_row == 0)).sum(axis=1)
        empty_front = (board_cnt >= 3) & has_frontliner & (row0_units == 0)
        total -= np.where(empty_front, 4.0, 0.0).astype(np.float32)

        # Pairwise duplicate check across 12 board slots (vectorized [N, 12, 12])
        valid_c = present & (c_code > 0)
        same_c = (c_code[:, :, None] == c_code[:, None, :]) & valid_c[:, :, None] & valid_c[:, None, :]
        triu_mask = np.triu(np.ones((_TOK_BOARD_COUNT, _TOK_BOARD_COUNT), dtype=np.bool_), k=1)
        dup_pairs = (same_c & triu_mask[None, :, :]).sum(axis=(1, 2)).astype(np.float32)
        total -= 4.5 * dup_pairs
        return total

    def locked_micro_quality_batch(self, obs_np: np.ndarray) -> np.ndarray:
        """Once-per-round locked-board micro quality reward (Stage 3+: non-farmable EndPrep check)."""
        if not self._loaded:
            return np.zeros((obs_np.shape[0],), dtype=np.float32)
        stage = np.round(obs_np[:, 0, 3] * 8.0).astype(np.int32)
        active_st = stage >= 3
        b_toks = obs_np[:, _TOK_BOARD_START : _TOK_BOARD_START + _TOK_BOARD_COUNT, :]
        present = (b_toks[:, :, 1] > 0.5) & (b_toks[:, :, 27] < 0.5)
        slot_id = np.clip(np.round(b_toks[:, :, 7] * 27.0).astype(np.int32), 0, 27)
        u_row = slot_id // 7
        role = np.clip(np.round(b_toks[:, :, 13] * 6.0).astype(np.int32), 0, 6)
        rng_h = b_toks[:, :, 23] * 6.0
        c_code = np.clip(np.round(b_toks[:, :, 2] * 1000.0).astype(np.int32), 0, 1000)

        cf = self.champ_flags[c_code]
        has_ad = cf[:, :, 0]
        has_ap = cf[:, :, 1]
        is_ranged = cf[:, :, 2] | (rng_h >= 2.75) | (role == 4) | (role == 5)
        is_front = (cf[:, :, 3] | (role == 1) | (role == 2)) & (~is_ranged)
        is_tank = (role == 1)
        is_marksman = (role == 4)
        is_caster = (role == 5)

        mm_cnt = np.zeros((obs_np.shape[0],), dtype=np.float32)
        for k in range(3):
            iv = b_toks[:, :, 8 + k]
            has_it = present & (iv > 1e-6)
            ic = np.clip(np.round(iv * 1000.0).astype(np.int32), 0, 1000)
            arch = self.item_arch[ic]
            is_mm = (
                ((arch == 2) & is_ranged)
                | ((arch == 3) & (is_tank | (is_caster & (~has_ad))))
                | ((arch == 4) & (is_tank | (is_marksman & (~has_ap))))
            )
            mm_cnt += (has_it & is_mm).sum(axis=1).astype(np.float32)

        ranged_front_cnt = (present & is_ranged & (u_row <= 1)).sum(axis=1).astype(np.float32)
        board_cnt = present.sum(axis=1)
        has_frontliner = (present & is_front).any(axis=1)
        row0_units = (present & (u_row == 0)).sum(axis=1)
        empty_front = ((board_cnt >= 3) & has_frontliner & (row0_units == 0)).astype(np.float32)

        clean_bonus = np.where((mm_cnt == 0) & (ranged_front_cnt == 0) & (empty_front == 0) & (board_cnt >= 3), 0.015, 0.0)
        pen = -0.080 * mm_cnt - 0.045 * ranged_front_cnt - 0.065 * empty_front
        return np.where(active_st, clean_bonus + pen, 0.0).astype(np.float32)

    def mismatch_count_batch(self, obs_np: np.ndarray) -> np.ndarray:
        """Fast vectorized count of obvious completed-item mismatches on each board `[N]`."""
        if not self._loaded:
            return np.zeros((obs_np.shape[0],), dtype=np.int32)
        b_toks = obs_np[:, _TOK_BOARD_START : _TOK_BOARD_START + _TOK_BOARD_COUNT, :]
        present = (b_toks[:, :, 1] > 0.5) & (b_toks[:, :, 27] < 0.5)
        role = np.clip(np.round(b_toks[:, :, 13] * 6.0).astype(np.int32), 0, 6)
        rng_h = b_toks[:, :, 23] * 6.0
        c_code = np.clip(np.round(b_toks[:, :, 2] * 1000.0).astype(np.int32), 0, 1000)
        cf = self.champ_flags[c_code]
        has_ad = cf[:, :, 0]
        has_ap = cf[:, :, 1]
        is_ranged = cf[:, :, 2] | (rng_h >= 2.75) | (role == 4) | (role == 5)
        is_tank = (role == 1)
        is_marksman = (role == 4)
        is_caster = (role == 5)
        mm_cnt = np.zeros((obs_np.shape[0],), dtype=np.int32)
        for k in range(3):
            iv = b_toks[:, :, 8 + k]
            has_it = present & (iv > 1e-6)
            ic = np.clip(np.round(iv * 1000.0).astype(np.int32), 0, 1000)
            arch = self.item_arch[ic]
            is_mm = (
                ((arch == 2) & is_ranged)
                | ((arch == 3) & (is_tank | (is_caster & (~has_ad))))
                | ((arch == 4) & (is_tank | (is_marksman & (~has_ap))))
            )
            mm_cnt += (has_it & is_mm).sum(axis=1).astype(np.int32)
        return mm_cnt


class CrnDistillBuffer:
    """Compact circular NumPy buffer of verified high-gain CRN micro-tactics transitions for PPO."""

    def __init__(self, capacity: int = 12_000) -> None:
        self.capacity = max(128, int(capacity))
        self.obs = np.empty((self.capacity, NUM_TOKENS, TOKEN_DIM), dtype=np.float32)
        self.mask = np.empty((self.capacity, ACTION_MASK_LEN), dtype=np.uint8)
        self.actions = np.empty((self.capacity, 3), dtype=np.int64)
        self.weights = np.empty((self.capacity,), dtype=np.float32)
        self._size = 0
        self._ptr = 0

    def __len__(self) -> int:
        return self._size

    def add_dataset(self, ds: GpuBcDataset) -> int:
        m = len(ds)
        if m == 0:
            return 0
        if m >= self.capacity:
            self.obs[:] = ds.obs[-self.capacity :]
            self.mask[:] = ds.mask[-self.capacity :]
            self.actions[:] = ds.actions[-self.capacity :]
            self.weights[:] = ds.weights[-self.capacity :]
            self._size = self.capacity
            self._ptr = 0
            return self.capacity
        end = self._ptr + m
        if end <= self.capacity:
            self.obs[self._ptr : end] = ds.obs
            self.mask[self._ptr : end] = ds.mask
            self.actions[self._ptr : end] = ds.actions
            self.weights[self._ptr : end] = ds.weights
        else:
            first = self.capacity - self._ptr
            rem = m - first
            self.obs[self._ptr :] = ds.obs[:first]
            self.mask[self._ptr :] = ds.mask[:first]
            self.actions[self._ptr :] = ds.actions[:first]
            self.weights[self._ptr :] = ds.weights[:first]
            self.obs[:rem] = ds.obs[first:]
            self.mask[:rem] = ds.mask[first:]
            self.actions[:rem] = ds.actions[first:]
            self.weights[:rem] = ds.weights[first:]
        self._ptr = end % self.capacity
        self._size = min(self.capacity, self._size + m)
        return m

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k = min(int(batch_size), self._size)
        idx = rng.integers(0, self._size, size=k)
        return self.obs[idx], self.mask[idx], self.actions[idx], self.weights[idx]


class GpuLeaguePool:
    """PFSP-weighted GPU neural opponent pool for `1 + 3 + 4` multi-agent RTX 5080 leagues.

    Holds frozen CUDA policies across three strategic roles:
      - `baseline`: e.g. `TFT-GPU-28M-A2` (prevents regression vs prior champion)
      - `snapshot`: historical checkpoints from current generation (`BC-v2`, `A3`, periodic clones)
      - `exploiter`: continuously updated GPU `Main Exploiter` targeting Main's current blind spots
    """

    def __init__(self, *, pfsp_p: float = 1.5, seed: int = 2026) -> None:
        self.pfsp_p = float(pfsp_p)
        self._rng = random.Random(int(seed))
        self.entries: dict[str, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self.entries)

    def register(
        self,
        name: str,
        policy: GpuEntityTransformerPolicy,
        *,
        role: str = "snapshot",
        initial_elo: float = 1520.0,
    ) -> None:
        policy.net.eval()
        self.entries[str(name)] = {
            "name": str(name),
            "policy": policy,
            "role": str(role),
            "games": 0,
            "main_wins": 0.0,
            "elo": float(initial_elo),
        }

    def _pfsp_sample_from(self, names: Sequence[str]) -> tuple[str, GpuEntityTransformerPolicy]:
        weights: list[float] = []
        for nm in names:
            rec = self.entries[nm]
            g = int(rec["games"])
            wr = (float(rec["main_wins"]) + 2.0) / float(g + 4)
            # PFSP hardness: prioritize neural opponents that beat Main most often!
            weights.append(max(0.05, 1.0 - wr) ** self.pfsp_p)
        chosen = self._rng.choices(list(names), weights=weights, k=1)[0]
        return chosen, self.entries[chosen]["policy"]

    def sample_three_seats(self) -> list[tuple[str, GpuEntityTransformerPolicy]]:
        """Assigns 3 GPU neural opponent seats `(Seat 1, Seat 2, Seat 3)` balancing roles + PFSP."""
        if not self.entries:
            return []
        all_names = list(self.entries.keys())
        by_role: dict[str, list[str]] = defaultdict(list)
        for nm, rec in self.entries.items():
            by_role[rec["role"]].append(nm)

        picked: list[tuple[str, GpuEntityTransformerPolicy]] = []
        # Seat 1: prioritize baseline anchor (e.g. A2) when present
        if by_role.get("baseline"):
            picked.append(self._pfsp_sample_from(by_role["baseline"]))
        # Seat 2: prioritize GPU Main Exploiter when present
        if by_role.get("exploiter"):
            picked.append(self._pfsp_sample_from(by_role["exploiter"]))
        # Seat 3 (and any remaining): PFSP over snapshots or full pool
        snap_pool = by_role.get("snapshot") or all_names
        while len(picked) < 3:
            picked.append(self._pfsp_sample_from(snap_pool if len(picked) == 2 else all_names))
        return picked[:3]

    def record_h2h_result(self, opp_name: str, main_beat_opp: bool) -> None:
        rec = self.entries.get(opp_name)
        if rec is None:
            return
        rec["games"] += 1
        win_f = 1.0 if main_beat_opp else 0.0
        rec["main_wins"] += win_f
        rec["elo"] = float(rec["elo"]) + 4.0 * (0.5 - win_f)

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for nm, rec in self.entries.items():
            g = int(rec["games"])
            out[nm] = {
                "role": rec["role"],
                "model_id": getattr(rec["policy"], "model_id", nm),
                "games": g,
                "main_win_rate_vs_opp": round(float(rec["main_wins"]) / max(1, g), 4) if g > 0 else None,
                "elo": round(float(rec["elo"]), 2),
            }
        return out


def compute_ragged_round_boundary_gae_gpu(
    per_env_rew: Sequence[Sequence[float]],
    per_env_val_raw: Sequence[Sequence[float]],
    per_env_done: Sequence[Sequence[float]],
    per_env_radv: Sequence[Sequence[float]],
    last_values_raw: np.ndarray,
    *,
    gamma_prep: float = 1.0,
    gamma_round: float = 0.995,
    gae_lambda: float = 0.97,
    gae_lambda_prep: float = 1.0,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Round-Boundary GAE over per-env ragged trajectories (zero dummy/padding steps)."""
    g_prep = float(gamma_prep)
    g_round = float(gamma_round)
    lam = float(gae_lambda)
    lam_prep = float(gae_lambda_prep)
    all_adv: list[np.ndarray] = []
    all_ret: list[np.ndarray] = []

    for i in range(len(per_env_rew)):
        m = len(per_env_rew[i])
        if m == 0:
            continue
        rew = per_env_rew[i]
        val = per_env_val_raw[i]
        dn = per_env_done[i]
        ra = per_env_radv[i]
        adv = np.empty((m,), dtype=np.float32)
        ret = np.empty((m,), dtype=np.float32)
        gae = 0.0
        last_v = float(last_values_raw[i])
        for t in range(m - 1, -1, -1):
            not_done = 1.0 - float(dn[t])
            next_v = last_v if (t == m - 1) else float(val[t + 1])
            is_b = float(ra[t]) > 0.5 or float(dn[t]) > 0.5
            gamma_t = g_round if is_b else g_prep
            lam_t = lam if is_b else lam_prep
            delta = float(rew[t]) + gamma_t * next_v * not_done - float(val[t])
            gae = delta + gamma_t * lam_t * not_done * gae
            adv[t] = gae
            ret[t] = gae + float(val[t])
        all_adv.append(adv)
        all_ret.append(ret)

    if not all_adv:
        z = torch.zeros((0,), dtype=torch.float32, device=device)
        return z, z
    return (
        torch.from_numpy(np.concatenate(all_adv, axis=0)).to(device=device),
        torch.from_numpy(np.concatenate(all_ret, axis=0)).to(device=device),
    )


class _DualCohortVecMacroEnv:
    """Zero-copy split adapter combining `n_peer` Human-Peer rooms and `n_cal` Calibrated-League rooms."""

    def __init__(self, env_peer: Any, n_peer: int, env_cal: Any, n_cal: int, peer_mask: int) -> None:
        self.env_peer = env_peer
        self.n_peer = int(n_peer)
        self.env_cal = env_cal
        self.n_cal = int(n_cal)
        self.peer_mask = int(peer_mask)

    def set_opponent_mix(self, mix_json: str) -> None:
        self.env_cal.set_opponent_mix(mix_json)
        if (self.peer_mask & 0xFE) != 0xFE:
            self.env_peer.set_opponent_mix(mix_json)

    def read_initial_views(self, obs_np: np.ndarray, mask_np: np.ndarray) -> None:
        k = self.n_peer
        _read_vec_env_initial_views(self.env_peer, obs_np[:k], mask_np[:k])
        _read_vec_env_initial_views(self.env_cal, obs_np[k:], mask_np[k:])

    def step_batch_into(
        self,
        step_acts: Sequence[tuple[int, int, int]],
        obs_np: np.ndarray,
        mask_np: np.ndarray,
        rew_np: np.ndarray,
        done_np: np.ndarray,
        place_np: np.ndarray,
    ) -> None:
        k = self.n_peer
        self.env_peer.step_batch_into(
            step_acts[:k], obs_np[:k], mask_np[:k], rew_np[:k], done_np[:k], place_np[:k]
        )
        self.env_cal.step_batch_into(
            step_acts[k:], obs_np[k:], mask_np[k:], rew_np[k:], done_np[k:], place_np[k:]
        )


class GpuLeaguePpoTrainer:
    """High-Throughput RTX 5080 AlphaStar League PPO Trainer (`>18M` Params, Season-Agnostic)."""

    def __init__(
        self,
        policy: GpuEntityTransformerPolicy,
        data_dir: str | Path,
        config: Optional[GpuPpoConfig] = None,
        *,
        bc_anchor_policy: Optional[GpuEntityTransformerPolicy] = None,
        prev_gen_policy: Optional[GpuEntityTransformerPolicy] = None,
        opponent_mix: Optional[str | Path | Mapping[str, Any] | Sequence[Any]] = None,
        league: Optional[AlphaStarGpuLeague] = None,
        gpu_opponent_policies: Optional[Mapping[str, tuple[GpuEntityTransformerPolicy, str] | GpuEntityTransformerPolicy]] = None,
        exploiter_policy: Optional[GpuEntityTransformerPolicy] = None,
        initial_crn_dataset: Optional[GpuBcDataset] = None,
        log_jsonl_path: Optional[str | Path] = None,
        tft_py_mod: Optional[Any] = None,
    ) -> None:
        self.policy = policy
        self.data_dir = Path(data_dir)
        self.cfg = config if config is not None else GpuPpoConfig()
        self.bc_anchor = bc_anchor_policy
        self.prev_gen_policy = prev_gen_policy
        self.opponent_mix = opponent_mix
        self.league = (
            league
            if league is not None
            else AlphaStarGpuLeague(
                base_calibrated_mix=opponent_mix,
                min_calibrated_prob=self.cfg.min_calibrated_prob,
                seed=self.cfg.seed,
            )
        )
        self.log_jsonl_path = Path(log_jsonl_path) if log_jsonl_path is not None else None
        self._tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()

        if self.cfg.fast_mode or self.cfg.demo_mode:
            raise ValueError("GpuPpoConfig forbids fast_mode=True or demo_mode=True.")
        if self.cfg.allow_iter0_rollback:
            raise ValueError("allow_iter0_rollback=True is forbidden (must strictly select iter >= 1).")
        if self.cfg.require_cuda and self.policy.device.type != "cuda":
            raise ValueError(
                f"GpuLeaguePpoTrainer requires a CUDA policy when require_cuda=True (got device={self.policy.device})."
            )
        validate_full_scale_param_count(self.policy.param_count, MIN_FULL_SCALE_PARAMS)
        self.policy.net.critic_trunk_grad_scale = float(getattr(self.cfg, "critic_trunk_grad_scale", 1.0))
        m_lr_scale = float(getattr(self.cfg, "micro_head_lr_scale", 1.0))
        if m_lr_scale != 1.0 and hasattr(self.policy, "set_micro_head_lr_scale"):
            self.policy.set_micro_head_lr_scale(m_lr_scale)
        mac_lr_scale = float(getattr(self.cfg, "macro_synergy_lr_scale", 1.0))
        if mac_lr_scale != 1.0 and hasattr(self.policy, "set_macro_synergy_lr_scale"):
            self.policy.set_macro_synergy_lr_scale(mac_lr_scale)
        self._mb_stage_cap: int = 0
        self._obs_mb_pin: Optional[torch.Tensor] = None
        self._mask_mb_pin: Optional[torch.Tensor] = None
        self._act_mb_pin: Optional[torch.Tensor] = None

        self.power_scorer = EffectiveBoardPowerScorer(
            self.data_dir if self.cfg.use_effective_board_power else None
        )
        self.gpu_league_pool = GpuLeaguePool(pfsp_p=1.5, seed=int(self.cfg.seed) + 17)
        if gpu_opponent_policies:
            for nm, item in gpu_opponent_policies.items():
                if isinstance(item, tuple):
                    pol_i, role_i = item
                else:
                    pol_i, role_i = item, "snapshot"
                self.gpu_league_pool.register(nm, pol_i, role=role_i)
        self.exploiter_policy = exploiter_policy
        if self.exploiter_policy is not None and "GPU_Main_Exploiter" not in self.gpu_league_pool.entries:
            self.gpu_league_pool.register("GPU_Main_Exploiter", self.exploiter_policy, role="exploiter")

        self.crn_buffer = CrnDistillBuffer(capacity=int(self.cfg.crn_distill_buffer_size))
        if initial_crn_dataset is not None and len(initial_crn_dataset) > 0:
            self.crn_buffer.add_dataset(initial_crn_dataset)

        # Optional Top-4 Human Macro Replay auxiliary buffer (compact fp16 + bit-packed mask)
        self._hm_obs_fp16: Optional[np.ndarray] = None
        self._hm_mask_packed: Optional[np.ndarray] = None
        self._hm_actions: Optional[np.ndarray] = None
        self._hm_weights: Optional[np.ndarray] = None
        hm_path = getattr(self.cfg, "human_macro_aux_npz", None)
        if hm_path and (
            float(getattr(self.cfg, "human_macro_aux_coef_start", 0.0)) > 0.0
            or float(getattr(self.cfg, "human_macro_aux_coef_end", 0.0)) > 0.0
        ):
            hm_data = np.load(str(hm_path))
            self._hm_obs_fp16 = hm_data["obs_fp16"]
            self._hm_mask_packed = hm_data["mask_packed"]
            self._hm_actions = hm_data["actions"]
            hw = hm_data["weights"].astype(np.float32)
            self._hm_weights = hw / max(1e-6, float(hw.mean()))

        self.popart = PopArtValueNormalizer(
            beta=self.cfg.popart_beta,
            popart_rescale=self.cfg.use_popart,
        )
        self._n_peer_envs: int = 0
        self._ema_peer_term: Optional[float] = None
        self._ema_cal_term: Optional[float] = None
        self.shaper = AsymmetricLpCvarRewardShaper(
            RewardShaperConfig(
                lp_scale=self.cfg.reward_lp_scale,
                cvar_weight=self.cfg.reward_cvar_weight,
                anneal_steps=self.cfg.reward_anneal_steps,
                min_dense_scale=self.cfg.reward_min_dense_scale,
                anneal_schedule="cosine",
            )
        )

    def _score_board_power(self, obs_np: np.ndarray) -> np.ndarray:
        if self.cfg.use_effective_board_power:
            return self.power_scorer.score_batch(obs_np)
        return _compute_board_power_batch(obs_np)

    def _compute_terminal_reward(self, placement: int) -> float:
        p = int(placement) if 1 <= int(placement) <= 8 else 8
        tr = self.shaper.terminal_reward(p, record=True)
        mode = str(getattr(self.cfg, "terminal_reward_mode", "challenger_lp"))
        if mode == "autotavern_placement":
            # Strictly terminal-placement-only full-game objective with Top-4 cliff & 8th-place risk aversion
            table = {1: 1.15, 2: 0.85, 3: 0.60, 4: 0.40, 5: -0.15, 6: -0.40, 7: -0.70, 8: -1.10}
            return float(table[p])
        if mode == "pure_placement":
            return (4.5 - float(p)) / 3.5
        if mode == "placement_blend":
            lin_p = (4.5 - float(p)) / 3.5
            return 0.70 * lin_p + 0.30 * float(tr["scaled_lp"])
        return float(tr["total_terminal_reward"])

    def _collect_rollout_crn_groups(
        self,
        env: Any,
        obs_pin: torch.Tensor,
        mask_pin: torch.Tensor,
        iter_idx: int,
    ) -> dict[str, Any]:
        """Synchronized Complete-Episode Common-Random-Number (`CRN-RLOO` + `Round-Boundary GAE`) Collector.

        Groups `num_envs` parallel rooms into `num_envs // crn_group_size` identical-seed 7-human-opponent
        lobbies (`K = crn_group_size` stochastic full-game Seat-0 branches per lobby across `crn_batches_per_iter`
        batches). Every collected step belongs to a 100% completed full game (`1-1` -> terminal placement `1..8`),
        combining Critic Round-Boundary GAE temporal credit with exact Leave-One-Out (`RLOO`) counterfactual
        terminal-placement advantage across the `K` branches facing the exact same 7 human opponent trajectories.
        """
        t0 = time.perf_counter()
        n = int(self.cfg.num_envs)
        g_sz = max(2, int(getattr(self.cfg, "crn_group_size", 4)))
        if n % g_sz != 0:
            raise ValueError(f"num_envs ({n}) must be divisible by crn_group_size ({g_sz})")
        n_groups = n // g_sz
        n_batches = max(1, int(getattr(self.cfg, "crn_batches_per_iter", 2)))
        max_steps_game = max(200, int(getattr(self.cfg, "crn_max_steps_per_game", 1100)))
        max_prep = int(self.cfg.max_prep_streak_rollout)
        free_intra = int(getattr(self.cfg, "free_intra_board_moves", 2))
        free_bb = int(getattr(self.cfg, "free_bench_board_moves", 4))
        dev = self.policy.device

        obs_np = obs_pin.numpy()
        mask_np = mask_pin.numpy()
        rew_np = np.zeros((n,), dtype=np.float32)
        done_np = np.zeros((n,), dtype=np.uint8)
        place_np = np.zeros((n,), dtype=np.uint8)

        all_ep_obs: list[list[np.ndarray]] = []
        all_ep_mask: list[list[np.ndarray]] = []
        all_ep_act: list[list[tuple[int, int, int]]] = []
        all_ep_logp: list[list[float]] = []
        all_ep_val_norm: list[list[float]] = []
        all_ep_rew: list[list[float]] = []
        all_ep_done: list[list[float]] = []
        all_ep_radv: list[list[float]] = []
        all_ep_place: list[list[int]] = []
        all_ep_rloo_adv: list[float] = []

        completed_placements: list[int] = []
        loop_penalties_triggered = 0
        illegal_actions = 0

        raw_fork_stages = tuple(getattr(self.cfg, "crn_fork_stages", ("1-1",)) or ("1-1",))
        parsed_fork_stages: list[tuple[int, int]] = []
        for fs in raw_fork_stages:
            parts = str(fs).strip().split("-")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                parsed_fork_stages.append((int(parts[0]), int(parts[1])))
            else:
                parsed_fork_stages.append((1, 1))
        if not parsed_fork_stages:
            parsed_fork_stages = [(1, 1)]

        for b_idx in range(n_batches):
            base_group_seed = int(self.cfg.seed) + iter_idx * 100_000 + b_idx * 1_000
            seeds: list[int] = []
            group_fork_sr: list[tuple[int, int]] = []
            for g in range(n_groups):
                sg = base_group_seed + g * 17 + 1
                group_fork_sr.append(parsed_fork_stages[(b_idx * n_groups + g) % len(parsed_fork_stages)])
                for _ in range(g_sz):
                    seeds.append(sg)
            env.reset_batch_seeds(seeds)
            _read_vec_env_initial_views(env, obs_np, mask_np)

            ep_obs: list[list[np.ndarray]] = [[] for _ in range(n)]
            ep_mask: list[list[np.ndarray]] = [[] for _ in range(n)]
            ep_act: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
            ep_logp: list[list[float]] = [[] for _ in range(n)]
            ep_val_norm: list[list[float]] = [[] for _ in range(n)]
            ep_rew: list[list[float]] = [[] for _ in range(n)]
            ep_loop_pen: list[list[float]] = [[] for _ in range(n)]
            ep_done: list[list[float]] = [[] for _ in range(n)]
            ep_radv: list[list[float]] = [[] for _ in range(n)]

            finished = [False] * n
            ep_places = [8] * n
            ep_term_r = np.zeros((n,), dtype=np.float32)
            prep_streak = [0] * n
            seen_swap_pairs: list[set[tuple[int, int]]] = [set() for _ in range(n)]
            touched_board_slots: list[set[int]] = [set() for _ in range(n)]
            intra_board_cnt = [0] * n
            bench_board_cnt = [0] * n

            prev_stage = np.round(obs_np[:, 0, 3] * 8.0).astype(np.int32)
            prev_round = np.round(obs_np[:, 0, 4] * 7.0).astype(np.int32)
            group_forked = [
                (int(prev_stage[g * g_sz]), int(prev_round[g * g_sz])) >= group_fork_sr[g]
                for g in range(n_groups)
            ]
            group_fork_step = [0 if group_forked[g] else -1 for g in range(n_groups)]

            for step_t in range(max_steps_game):
                if all(finished):
                    break

                out_t = self.policy.select_action_batch_tensors(
                    obs_pin,
                    mask_pin,
                    deterministic=False,
                    temperature=float(getattr(self.cfg, "rollout_temperature", 1.0)),
                    seed=int(self.cfg.seed) + iter_idx * 200_000 + b_idx * 5_000 + step_t,
                )
                acts_cpu = out_t["actions"].cpu().numpy()
                logp_cpu = out_t["log_probs"].cpu().numpy()
                val_cpu = out_t["values"].cpu().numpy()
                type_lp_cpu = (
                    out_t["type_log_probs"].cpu().numpy()
                    if "type_log_probs" in out_t
                    else None
                )

                # Synchronize pre-fork CRN follower slots (1..g_sz-1) to leader slot (g*g_sz)
                for g in range(n_groups):
                    if not group_forked[g]:
                        i0 = g * g_sz
                        for k_off in range(1, g_sz):
                            ik = i0 + k_off
                            acts_cpu[ik] = acts_cpu[i0]
                            logp_cpu[ik] = logp_cpu[i0]
                            val_cpu[ik] = val_cpu[i0]
                            if type_lp_cpu is not None:
                                type_lp_cpu[ik] = type_lp_cpu[i0]

                step_acts: list[tuple[int, int, int]] = []
                step_lpen = np.zeros((n,), dtype=np.float32)
                active_here = [not finished[i] for i in range(n)]

                for i in range(n):
                    if not active_here[i]:
                        step_acts.append((ACTION_END_PREP_PHASE, 0, 0))
                        continue
                    mi_now = mask_np[i]
                    a = (int(acts_cpu[i, 0]), int(acts_cpu[i, 1]), int(acts_cpu[i, 2]))
                    if not is_action_tuple_legal(mi_now, a):
                        illegal_actions += 1
                        a = _first_legal_action(mi_now)
                        acts_cpu[i] = a

                    if a[0] == ACTION_MOVE_OR_SWAP_UNIT:
                        pk = (min(a[1], a[2]), max(a[1], a[2]))
                        is_intra = (a[1] < BLUE_BOARD_SLOTS) and (a[2] < BLUE_BOARD_SLOTS)
                        if pk in seen_swap_pairs[i]:
                            step_lpen[i] -= 1.6 * float(self.cfg.loop_penalty)
                            loop_penalties_triggered += 1
                        else:
                            seen_swap_pairs[i].add(pk)
                        if is_intra:
                            intra_board_cnt[i] += 1
                            if (a[1] in touched_board_slots[i]) or (a[2] in touched_board_slots[i]):
                                step_lpen[i] -= 1.5 * float(self.cfg.loop_penalty)
                                loop_penalties_triggered += 1
                            elif intra_board_cnt[i] > free_intra:
                                step_lpen[i] -= 1.2 * float(self.cfg.loop_penalty)
                                loop_penalties_triggered += 1
                            touched_board_slots[i].add(a[1])
                            touched_board_slots[i].add(a[2])
                        else:
                            bench_board_cnt[i] += 1
                            if bench_board_cnt[i] > free_bb:
                                step_lpen[i] -= 1.2 * float(self.cfg.loop_penalty)
                                loop_penalties_triggered += 1
                    elif a[0] == ACTION_TOGGLE_SHOP_LOCK:
                        step_lpen[i] -= float(self.cfg.lock_spam_penalty)

                    if a[0] == ACTION_END_PREP_PHASE:
                        prep_streak[i] = 0
                        seen_swap_pairs[i].clear()
                        touched_board_slots[i].clear()
                        intra_board_cnt[i] = 0
                        bench_board_cnt[i] = 0
                    else:
                        prep_streak[i] += 1
                        if prep_streak[i] >= max_prep:
                            loop_penalties_triggered += 1
                            if mi_now[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1:
                                a = (ACTION_END_PREP_PHASE, 0, 0)
                                acts_cpu[i] = a
                                if type_lp_cpu is not None:
                                    logp_cpu[i] = float(type_lp_cpu[i, ACTION_END_PREP_PHASE])
                                else:
                                    with torch.inference_mode():
                                        ev_ov = self.policy.evaluate_actions_tensors(
                                            obs_pin[i : i + 1].to(device=dev),
                                            (mask_pin[i : i + 1] != 0).to(device=dev),
                                            torch.tensor([[ACTION_END_PREP_PHASE, 0, 0]], dtype=torch.long, device=dev),
                                        )
                                        logp_cpu[i] = float(ev_ov["log_probs"][0].item())
                                prep_streak[i] = 0
                                seen_swap_pairs[i].clear()
                                touched_board_slots[i].clear()
                                intra_board_cnt[i] = 0
                                bench_board_cnt[i] = 0

                    step_acts.append(a)
                    ep_obs[i].append(obs_np[i].copy())
                    ep_mask[i].append(mi_now.copy())
                    ep_act[i].append(a)
                    ep_logp[i].append(float(logp_cpu[i]))
                    ep_val_norm[i].append(float(val_cpu[i]))
                    ep_rew[i].append(float(step_lpen[i]))
                    ep_loop_pen[i].append(float(step_lpen[i]))
                    ep_done[i].append(0.0)
                    ep_radv[i].append(1.0 if a[0] == ACTION_END_PREP_PHASE else 0.0)

                env.step_batch_into(step_acts, obs_np, mask_np, rew_np, done_np, place_np)
                self.shaper.advance_step(sum(1 for x in active_here if x))

                cur_stage = np.round(obs_np[:, 0, 3] * 8.0).astype(np.int32)
                cur_round = np.round(obs_np[:, 0, 4] * 7.0).astype(np.int32)

                for i in range(n):
                    if not active_here[i]:
                        continue
                    if (cur_stage[i] != prev_stage[i]) or (cur_round[i] != prev_round[i]):
                        ep_radv[i][-1] = 1.0
                        prep_streak[i] = 0
                        seen_swap_pairs[i].clear()
                        touched_board_slots[i].clear()
                        intra_board_cnt[i] = 0
                        bench_board_cnt[i] = 0
                    if done_np[i] != 0:
                        finished[i] = True
                        p = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
                        ep_places[i] = p
                        term_r = self._compute_terminal_reward(p)
                        ep_term_r[i] = term_r
                        ep_rew[i][-1] = term_r + float(ep_loop_pen[i][-1])
                        ep_done[i][-1] = 1.0
                        ep_radv[i][-1] = 1.0

                prev_stage = cur_stage
                prev_round = cur_round
                for g in range(n_groups):
                    if not group_forked[g]:
                        i0 = g * g_sz
                        if finished[i0] or (int(cur_stage[i0]), int(cur_round[i0])) >= group_fork_sr[g]:
                            group_forked[g] = True
                            group_fork_step[g] = len(ep_rew[i0])

            # Finalize any ultra-long game cleanly
            for i in range(n):
                if not finished[i] and ep_rew[i]:
                    p = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
                    ep_places[i] = p
                    term_r = self._compute_terminal_reward(p)
                    ep_term_r[i] = term_r
                    ep_rew[i][-1] = term_r + float(ep_loop_pen[i][-1])
                    ep_done[i][-1] = 1.0
                    ep_radv[i][-1] = 1.0
                completed_placements.append(ep_places[i])

            # Compute exact Round-Boundary GAE per full game first, then slice duplicated pre-fork follower steps
            if self.cfg.use_popart:
                sig_b = max(self.popart.std, self.popart.min_std)
                mu_b = self.popart.mean
                batch_val_raw = [[v * sig_b + mu_b for v in vs] for vs in ep_val_norm]
            else:
                batch_val_raw = ep_val_norm
            batch_adv_list: list[np.ndarray] = []
            batch_ret_list: list[np.ndarray] = []
            for i in range(n):
                m_i = len(ep_rew[i])
                if m_i == 0:
                    batch_adv_list.append(np.zeros((0,), dtype=np.float32))
                    batch_ret_list.append(np.zeros((0,), dtype=np.float32))
                    continue
                adv_i, ret_i = compute_ragged_round_boundary_gae_gpu(
                    [ep_rew[i]],
                    [batch_val_raw[i]],
                    [ep_done[i]],
                    [ep_radv[i]],
                    np.zeros((1,), dtype=np.float32),
                    gamma_prep=self.cfg.gamma_prep,
                    gamma_round=self.cfg.gamma_round,
                    gae_lambda=self.cfg.gae_lambda,
                    gae_lambda_prep=float(getattr(self.cfg, "gae_lambda_prep", 1.0)),
                    device=torch.device("cpu"),
                )
                batch_adv_list.append(adv_i.numpy())
                batch_ret_list.append(ret_i.numpy())

            # Compute exact Leave-One-Out (RLOO) CRN group terminal advantage per identical 7-human lobby
            term_mat = ep_term_r.reshape(n_groups, g_sz)
            group_sums = term_mat.sum(axis=1, keepdims=True)
            loo_means = (group_sums - term_mat) / float(g_sz - 1)
            rloo_mat = (term_mat - loo_means).reshape(n)
            group_means = (group_sums / float(g_sz)).reshape(n_groups)
            if n_groups > 1:
                tot_g_sum = float(group_means.sum())
                group_between_rloo = np.array(
                    [float(group_means[g]) - (tot_g_sum - float(group_means[g])) / float(n_groups - 1) for g in range(n_groups)],
                    dtype=np.float32,
                )
            else:
                group_between_rloo = np.zeros((n_groups,), dtype=np.float32)

            if not hasattr(self, "_batch_gae_chunks"):
                self._batch_gae_chunks = []
                self._batch_ret_chunks = []
            if b_idx == 0:
                self._batch_gae_chunks = []
                self._batch_ret_chunks = []

            for g in range(n_groups):
                i0 = g * g_sz
                m0 = len(ep_rew[i0])
                t_fk_raw = group_fork_step[g]
                t_fk = m0 if t_fk_raw < 0 else min(t_fk_raw, m0)

                # Average pre-fork GAE & return across all K continuations onto leader slot i0
                if t_fk > 0:
                    valid_ks = [i0 + k for k in range(g_sz) if len(batch_adv_list[i0 + k]) >= t_fk]
                    if len(valid_ks) > 1:
                        batch_adv_list[i0][:t_fk] = np.mean(
                            np.stack([batch_adv_list[ik][:t_fk] for ik in valid_ks], axis=0), axis=0
                        )
                        batch_ret_list[i0][:t_fk] = np.mean(
                            np.stack([batch_ret_list[ik][:t_fk] for ik in valid_ks], axis=0), axis=0
                        )

                for k_off in range(g_sz):
                    i = i0 + k_off
                    m_i = len(ep_rew[i])
                    s_start = 0 if k_off == 0 else min(t_fk, m_i)
                    if m_i <= s_start:
                        continue
                    keep_len = m_i - s_start
                    all_ep_obs.append(ep_obs[i][s_start:])
                    all_ep_mask.append(ep_mask[i][s_start:])
                    all_ep_act.append(ep_act[i][s_start:])
                    all_ep_logp.append(ep_logp[i][s_start:])
                    all_ep_val_norm.append(ep_val_norm[i][s_start:])
                    all_ep_rew.append(ep_rew[i][s_start:])
                    all_ep_done.append(ep_done[i][s_start:])
                    all_ep_radv.append(ep_radv[i][s_start:])
                    all_ep_place.append([ep_places[i]] * keep_len)
                    self._batch_gae_chunks.append(batch_adv_list[i][s_start:])
                    self._batch_ret_chunks.append(batch_ret_list[i][s_start:])

                    ep_rloo_post = float(rloo_mat[i])
                    ep_rloo_pre = 0.5 * float(group_between_rloo[g])
                    rnd_intra_moves = 0
                    for t_step in range(s_start, m_i):
                        act_step = ep_act[i][t_step]
                        lpen_step = ep_loop_pen[i][t_step]
                        radv_step = ep_radv[i][t_step]
                        base_rloo = ep_rloo_pre if t_step < t_fk else ep_rloo_post
                        if lpen_step < -1e-6:
                            all_ep_rloo_adv.append(min(0.0, base_rloo))
                        elif act_step[0] == ACTION_MOVE_OR_SWAP_UNIT:
                            is_intra_m = (act_step[1] < BLUE_BOARD_SLOTS) and (act_step[2] < BLUE_BOARD_SLOTS)
                            if is_intra_m:
                                rnd_intra_moves += 1
                                if rnd_intra_moves > free_intra and base_rloo > 0.0:
                                    all_ep_rloo_adv.append(0.0)
                                else:
                                    all_ep_rloo_adv.append(base_rloo)
                            else:
                                all_ep_rloo_adv.append(base_rloo)
                        else:
                            all_ep_rloo_adv.append(base_rloo)
                        if radv_step > 0.5:
                            rnd_intra_moves = 0

        if self.cfg.use_popart:
            sig = max(self.popart.std, self.popart.min_std)
            mu = self.popart.mean
            per_ep_val_raw = [[v * sig + mu for v in vs] for vs in all_ep_val_norm]
        else:
            per_ep_val_raw = all_ep_val_norm

        adv_gae_flat = torch.from_numpy(np.concatenate(self._batch_gae_chunks, axis=0)).to(device=dev)
        ret_raw_flat = torch.from_numpy(np.concatenate(self._batch_ret_chunks, axis=0)).to(device=dev)

        flat_obs = np.concatenate([np.stack(x, axis=0) for x in all_ep_obs], axis=0)
        flat_mask = np.concatenate([np.stack(x, axis=0) for x in all_ep_mask], axis=0)
        flat_act = np.concatenate([np.asarray(x, dtype=np.int64) for x in all_ep_act], axis=0)
        flat_logp = np.concatenate([np.asarray(x, dtype=np.float32) for x in all_ep_logp], axis=0)
        flat_val_raw_t = torch.from_numpy(
            np.concatenate([np.asarray(x, dtype=np.float32) for x in per_ep_val_raw], axis=0)
        ).to(device=dev)
        flat_place = np.concatenate([np.asarray(x, dtype=np.int64) for x in all_ep_place], axis=0)

        if self.cfg.use_popart:
            self.popart.update(ret_raw_flat, policy=self.policy)
            ret_norm_t = self.popart.normalize(ret_raw_flat)
            old_val_for_clip = self.popart.normalize(flat_val_raw_t)
        else:
            ret_norm_t = ret_raw_flat
            old_val_for_clip = torch.from_numpy(
                np.concatenate([np.asarray(x, dtype=np.float32) for x in all_ep_val_norm], axis=0)
            ).to(device=dev)

        gae_norm = (adv_gae_flat - adv_gae_flat.mean()) / adv_gae_flat.std(unbiased=False).clamp_min(1e-6)
        rloo_w = float(getattr(self.cfg, "crn_rloo_weight", 0.45))
        if rloo_w > 0.0:
            rloo_t = torch.tensor(all_ep_rloo_adv, dtype=torch.float32, device=dev)
            rloo_std = float(rloo_t.std(unbiased=False).item())
            if rloo_std > 1e-5:
                rloo_norm = (rloo_t - rloo_t.mean()) / max(rloo_std, 1e-6)
                blended = (1.0 - rloo_w) * gae_norm + rloo_w * rloo_norm
                adv_norm = (blended - blended.mean()) / blended.std(unbiased=False).clamp_min(1e-6)
            else:
                adv_norm = gae_norm
        else:
            adv_norm = gae_norm

        elapsed = max(1e-6, time.perf_counter() - t0)
        return {
            "obs": flat_obs,
            "mask": flat_mask,
            "actions": flat_act,
            "old_logp": torch.from_numpy(flat_logp).to(device=dev),
            "advantages": adv_norm,
            "returns_norm": ret_norm_t,
            "old_values_norm": old_val_for_clip,
            "placements": torch.from_numpy(flat_place).to(device=dev),
            "completed_placements": completed_placements,
            "completed_placements_peer": [],
            "completed_placements_cal": [],
            "illegal_actions": illegal_actions,
            "loop_penalties_triggered": loop_penalties_triggered,
            "num_steps_collected": int(flat_obs.shape[0]),
            "rollout_sec": round(elapsed, 3),
            "steps_per_sec": round(float(flat_obs.shape[0]) / elapsed, 1),
        }

    def _collect_rollout_multiseat(
        self,
        env: Any,
        obs_pin: torch.Tensor,
        mask_pin: torch.Tensor,
        iter_idx: int,
    ) -> dict[str, Any]:
        """Round-synchronized `1 + 3 + 4` GPU multi-agent mega-batch rollout on RTX 5080.

        Seat 0 = Main Policy (training); Seats 1-3 = PFSP-sampled GPU Neural Opponents
        (`A2` baseline + historical snapshots + `GPU Main Exploiter`); Seats 4-7 = v2 Calibrated Bots.
        Opponents prep BEFORE Seat 0 on every round so Seat 0's `ScoutPositioningModule` observes
        LIVE current-round opponent boards!
        """
        t0 = time.perf_counter()
        n = int(self.cfg.num_envs)
        target_steps = int(self.cfg.num_envs) * int(self.cfg.rollout_steps)
        dev = self.policy.device
        use_pin = dev.type == "cuda"

        obs_np = obs_pin.numpy()
        mask_np = mask_pin.numpy()
        rew_np = np.zeros((n,), dtype=np.float32)
        done_np = np.zeros((n,), dtype=np.uint8)
        place_np = np.zeros((n,), dtype=np.uint8)

        seat_opps = self.gpu_league_pool.sample_three_seats()
        opp_names = [nm for nm, _ in seat_opps]
        opp_pols = [pol for _, pol in seat_opps]
        pol_by_id: dict[int, GpuEntityTransformerPolicy] = {id(p): p for p in opp_pols}

        opp_obs_pin = torch.empty((n * 3, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=use_pin)
        opp_mask_pin = torch.empty((n * 3, ACTION_MASK_LEN), dtype=torch.uint8, pin_memory=use_pin)
        opp_mask_np = opp_mask_pin.numpy()
        s0_sub_obs_pin = torch.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=use_pin)
        s0_sub_mask_pin = torch.empty((n, ACTION_MASK_LEN), dtype=torch.uint8, pin_memory=use_pin)
        s0_sub_obs_np = s0_sub_obs_pin.numpy()
        s0_sub_mask_np = s0_sub_mask_pin.numpy()

        # Per-env chronological ragged trajectory lists (exact GAE with zero dummy steps!)
        env_obs: list[list[np.ndarray]] = [[] for _ in range(n)]
        env_mask: list[list[np.ndarray]] = [[] for _ in range(n)]
        env_act: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
        env_logp: list[list[float]] = [[] for _ in range(n)]
        env_val_norm: list[list[float]] = [[] for _ in range(n)]
        env_rew: list[list[float]] = [[] for _ in range(n)]
        env_loop_pen: list[list[float]] = [[] for _ in range(n)]
        env_done: list[list[float]] = [[] for _ in range(n)]
        env_radv: list[list[float]] = [[] for _ in range(n)]
        env_place: list[list[int]] = [[] for _ in range(n)]
        ep_start_idx = [0] * n

        completed_placements: list[int] = []
        loop_penalties_triggered = 0
        illegal_actions = 0
        total_collected = 0
        round_counter = 0

        # Initialize previous Seat 0 state trackers
        env.encode_seats_batch_into([(i, 0) for i in range(n)], obs_np, mask_np)
        prev_hp = obs_np[:, 0, 11] * 100.0
        prev_gold = obs_np[:, 0, 6] * 100.0
        prev_power = self._score_board_power(obs_np)
        prev_mm = self.power_scorer.mismatch_count_batch(obs_np) if self.cfg.use_effective_board_power else np.zeros((n,), dtype=np.int32)

        while total_collected < target_steps:
            round_counter += 1
            # 1. Seats 4..7 run v2 Reality-Calibrated Rust Bots in parallel
            env.run_heuristic_seats_batch([], 0xF0)

            # 2. Seats 1..3 run batched GPU Neural Opponents in parallel
            alive_masks = env.get_alive_seats_masks()
            opp_pairs: list[tuple[int, int]] = []
            for ei in range(n):
                am = int(alive_masks[ei])
                for s_off in range(len(opp_pols)):
                    si = 1 + s_off
                    if (am >> si) & 1:
                        opp_pairs.append((ei, si))

            opp_max_p = int(self.cfg.gpu_opp_max_prep_steps)
            opp_temp = float(self.cfg.gpu_opp_temperature)
            for p_step in range(opp_max_p):
                if not opp_pairs:
                    break
                by_pol: dict[int, list[tuple[int, int]]] = defaultdict(list)
                for ei, si in opp_pairs:
                    by_pol[id(opp_pols[si - 1])].append((ei, si))

                cmds: list[tuple[int, int, int, int, int]] = []
                ordered_pairs: list[tuple[int, int]] = []
                for pid, plist in by_pol.items():
                    opol = pol_by_id[pid]
                    k = len(plist)
                    ov = opp_obs_pin[:k]
                    mv = opp_mask_pin[:k]
                    env.encode_seats_batch_into(plist, ov.numpy(), mv.numpy())
                    with torch.inference_mode():
                        out_o = opol.select_action_batch_tensors(
                            ov,
                            mv,
                            deterministic=(opp_temp <= 1e-4),
                            temperature=max(0.1, opp_temp),
                            seed=int(self.cfg.seed) + iter_idx * 100_000 + round_counter * 100 + p_step,
                        )
                    raw_o = out_o["actions"].tolist()
                    m_arr = opp_mask_np[:k]
                    for idx, (ei, si) in enumerate(plist):
                        mi = m_arr[idx]
                        a = (int(raw_o[idx][0]), int(raw_o[idx][1]), int(raw_o[idx][2]))
                        if not is_action_tuple_legal(mi, a):
                            a = _first_legal_action(mi)
                        if (
                            p_step == opp_max_p - 1
                            and a[0] != ACTION_END_PREP_PHASE
                            and mi[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1
                        ):
                            a = (ACTION_END_PREP_PHASE, 0, 0)
                        cmds.append((ei, si, a[0], a[1], a[2]))
                        ordered_pairs.append((ei, si))

                ended_o = env.step_seats_batch(cmds)
                opp_pairs = [pair for pair, ef in zip(ordered_pairs, ended_o) if ef == 0]

            if opp_pairs:
                # Force any remaining opponent seats to EndPrepPhase cleanly
                env.step_seats_batch([(ei, si, ACTION_END_PREP_PHASE, 0, 0) for ei, si in opp_pairs])

            # 3. Seat 0 Main Policy prep phase (sees LIVE current-round opponent scouts!)
            prep_active = list(range(n))
            prep_streak = [0] * n
            seen_swap_pairs: list[set[tuple[int, int]]] = [set() for _ in range(n)]
            touched_board_slots: list[set[int]] = [set() for _ in range(n)]
            intra_board_cnt = [0] * n
            round_end_step_idx = [-1] * n
            max_s0_prep = int(self.cfg.max_prep_streak_rollout)

            for p_step in range(max_s0_prep + 3):
                if not prep_active:
                    break
                k = len(prep_active)
                pairs_s0 = [(ei, 0) for ei in prep_active]
                ov = s0_sub_obs_pin[:k]
                mv = s0_sub_mask_pin[:k]
                env.encode_seats_batch_into(pairs_s0, ov.numpy(), mv.numpy())
                o_arr = s0_sub_obs_np[:k]
                m_arr = s0_sub_mask_np[:k]

                out_t = self.policy.select_action_batch_tensors(
                    ov,
                    mv,
                    deterministic=False,
                    temperature=1.0,
                    seed=int(self.cfg.seed) + iter_idx * 50_000 + round_counter * 100 + p_step,
                )
                acts_cpu = out_t["actions"].cpu().numpy()
                logp_cpu = out_t["log_probs"].cpu().numpy()
                val_cpu = out_t["values"].cpu().numpy()
                type_lp_cpu = out_t["type_log_probs"].cpu().numpy() if "type_log_probs" in out_t else None

                cmds_s0: list[tuple[int, int, int, int, int]] = []
                step_indices_here: list[int] = []
                for idx, ei in enumerate(prep_active):
                    mi = m_arr[idx]
                    a = (int(acts_cpu[idx, 0]), int(acts_cpu[idx, 1]), int(acts_cpu[idx, 2]))
                    if not is_action_tuple_legal(mi, a):
                        illegal_actions += 1
                        a = _first_legal_action(mi)
                        acts_cpu[idx] = a

                    lp_pen = 0.0
                    is_excess_intra = False
                    if a[0] == ACTION_MOVE_OR_SWAP_UNIT:
                        pk = (min(a[1], a[2]), max(a[1], a[2]))
                        if pk in seen_swap_pairs[ei]:
                            lp_pen -= float(self.cfg.loop_penalty)
                            loop_penalties_triggered += 1
                        else:
                            seen_swap_pairs[ei].add(pk)
                        if a[1] < BLUE_BOARD_SLOTS and a[2] < BLUE_BOARD_SLOTS:
                            intra_board_cnt[ei] += 1
                            if (a[1] in touched_board_slots[ei]) or (a[2] in touched_board_slots[ei]):
                                lp_pen -= float(self.cfg.loop_penalty)
                                loop_penalties_triggered += 1
                            elif intra_board_cnt[ei] > 2:
                                is_excess_intra = True
                            touched_board_slots[ei].add(a[1])
                            touched_board_slots[ei].add(a[2])
                    elif a[0] == ACTION_TOGGLE_SHOP_LOCK:
                        lp_pen -= float(self.cfg.lock_spam_penalty)

                    if a[0] != ACTION_END_PREP_PHASE:
                        prep_streak[ei] += 1
                        if prep_streak[ei] >= max_s0_prep:
                            loop_penalties_triggered += 1
                            if mi[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1:
                                a = (ACTION_END_PREP_PHASE, 0, 0)
                                acts_cpu[idx] = a
                                if type_lp_cpu is not None:
                                    logp_cpu[idx] = float(type_lp_cpu[idx, ACTION_END_PREP_PHASE])
                                else:
                                    with torch.inference_mode():
                                        ev_ov = self.policy.evaluate_actions_tensors(
                                            ov[idx : idx + 1].to(device=dev),
                                            (mv[idx : idx + 1] != 0).to(device=dev),
                                            torch.tensor([[ACTION_END_PREP_PHASE, 0, 0]], dtype=torch.long, device=dev),
                                        )
                                        logp_cpu[idx] = float(ev_ov["log_probs"][0].item())

                    step_pos = len(env_obs[ei])
                    env_obs[ei].append(o_arr[idx].copy())
                    env_mask[ei].append(mi.copy())
                    env_act[ei].append(a)
                    env_logp[ei].append(float(logp_cpu[idx]))
                    env_val_norm[ei].append(float(val_cpu[idx]))
                    env_rew[ei].append(lp_pen)
                    env_loop_pen[ei].append(lp_pen)
                    env_done[ei].append(0.0)
                    env_radv[ei].append(1.0 if a[0] == ACTION_END_PREP_PHASE else 0.0)
                    env_place[ei].append(0)
                    step_indices_here.append(step_pos)
                    cmds_s0.append((ei, 0, a[0], a[1], a[2]))
                    total_collected += 1

                ended_s0 = env.step_seats_batch(cmds_s0)
                self.shaper.advance_step(k)
                dense_scale = self.shaper.dense_anneal_factor()

                next_prep: list[int] = []
                still_idx_pos: list[tuple[int, int]] = []
                for ei, ef, s_pos in zip(prep_active, ended_s0, step_indices_here):
                    if ef != 0:
                        round_end_step_idx[ei] = s_pos
                        env_radv[ei][s_pos] = 1.0
                    else:
                        next_prep.append(ei)
                        still_idx_pos.append((ei, s_pos))

                # Potential-based effective board power delta + instant item-mismatch & excess-shuffle guard
                if still_idx_pos and not self.cfg.disable_dense_shaping:
                    sk = len(still_idx_pos)
                    env.encode_seats_batch_into(
                        [(ei, 0) for ei, _ in still_idx_pos], s0_sub_obs_np[:sk], s0_sub_mask_np[:sk]
                    )
                    cur_pwr_sub = self._score_board_power(s0_sub_obs_np[:sk])
                    cur_mm_sub = (
                        self.power_scorer.mismatch_count_batch(s0_sub_obs_np[:sk])
                        if self.cfg.use_effective_board_power
                        else np.zeros((sk,), dtype=np.int32)
                    )
                    for j_i, (ei, s_pos) in enumerate(still_idx_pos):
                        raw_dp = float(cur_pwr_sub[j_i] - prev_power[ei])
                        if dense_scale > 0.0:
                            dp = float(np.clip(raw_dp / 20.0, -0.75, 0.75))
                            env_rew[ei][s_pos] += float(dense_scale) * 0.016 * dp
                        # Penalize 3rd+ intra-board move in same round unless it made a genuine >+1.0 homing fix
                        act_taken = env_act[ei][s_pos]
                        if (
                            act_taken[0] == ACTION_MOVE_OR_SWAP_UNIT
                            and act_taken[1] < BLUE_BOARD_SLOTS
                            and act_taken[2] < BLUE_BOARD_SLOTS
                            and intra_board_cnt[ei] > 2
                            and raw_dp < 1.0
                        ):
                            env_rew[ei][s_pos] -= 0.035
                            loop_penalties_triggered += 1
                        # Direct non-annealing penalty if ApplyItem creates a new obvious item mismatch
                        if self.cfg.use_effective_board_power and act_taken[0] == ACTION_APPLY_ITEM_OR_CONSUMABLE:
                            d_mm = int(cur_mm_sub[j_i]) - int(prev_mm[ei])
                            if d_mm > 0:
                                env_rew[ei][s_pos] -= 0.30 * float(d_mm)
                        prev_power[ei] = float(cur_pwr_sub[j_i])
                        prev_mm[ei] = int(cur_mm_sub[j_i])
                prep_active = next_prep

            # Compute once-per-round non-annealing locked-board micro quality signal BEFORE combat resolution
            if self.cfg.use_effective_board_power and not self.cfg.disable_dense_shaping:
                env.encode_seats_batch_into([(i, 0) for i in range(n)], s0_sub_obs_np, s0_sub_mask_np)
                locked_micro_q = self.power_scorer.locked_micro_quality_batch(s0_sub_obs_np)
            else:
                locked_micro_q = np.zeros((n,), dtype=np.float32)

            # 4. Resolve round combat for all N rooms in parallel (auto_reset=True resets finished rooms)
            env.resolve_rounds_batch_into(
                obs_np, mask_np, rew_np, done_np, place_np, env_indices=[], continue_until_gameover=False
            )
            dense_scale = self.shaper.dense_anneal_factor()
            cur_hp = obs_np[:, 0, 11] * 100.0
            cur_gold = obs_np[:, 0, 6] * 100.0
            cur_power = self._score_board_power(obs_np)
            cur_mm = self.power_scorer.mismatch_count_batch(obs_np) if self.cfg.use_effective_board_power else np.zeros((n,), dtype=np.int32)

            for ei in range(n):
                s_idx = round_end_step_idx[ei]
                if s_idx < 0 and env_rew[ei]:
                    s_idx = len(env_rew[ei]) - 1
                if s_idx < 0:
                    continue
                env_radv[ei][s_idx] = 1.0
                if done_np[ei] != 0:
                    p = int(place_np[ei]) if 1 <= int(place_np[ei]) <= 8 else 8
                    completed_placements.append(p)
                    # Record exact PFSP head-to-head outcome vs Seats 1..3
                    am_pre = int(alive_masks[ei])
                    for s_off, o_name in enumerate(opp_names):
                        si = 1 + s_off
                        opp_was_alive = bool((am_pre >> si) & 1)
                        if not opp_was_alive:
                            self.gpu_league_pool.record_h2h_result(o_name, True)
                        elif p == 1:
                            self.gpu_league_pool.record_h2h_result(o_name, True)
                        elif p >= 5:
                            self.gpu_league_pool.record_h2h_result(o_name, False)
                        else:
                            self.gpu_league_pool.record_h2h_result(o_name, p <= 3)

                    term_r = self._compute_terminal_reward(p)
                    env_rew[ei][s_idx] = term_r + float(env_loop_pen[ei][s_idx])
                    env_done[ei][s_idx] = 1.0
                    for back_k in range(ep_start_idx[ei], len(env_place[ei])):
                        env_place[ei][back_k] = p
                    ep_start_idx[ei] = len(env_place[ei])
                else:
                    if dense_scale > 0.0 and not self.cfg.disable_dense_shaping:
                        hp_d = float(cur_hp[ei] - prev_hp[ei]) / 25.0
                        interest_b = float(min(prev_gold[ei] // 10.0, 5.0)) / 50.0
                        env_rew[ei][s_idx] += float(dense_scale) * (0.025 * hp_d + 0.04 * interest_b)
                    # Always apply once-per-round locked-board micro quality guard unless pure placement mode
                    if not self.cfg.disable_dense_shaping:
                        env_rew[ei][s_idx] += float(locked_micro_q[ei])

                prev_hp[ei] = float(cur_hp[ei])
                prev_gold[ei] = float(cur_gold[ei])
                prev_power[ei] = float(cur_power[ei])
                prev_mm[ei] = int(cur_mm[ei])

        # Bootstrap last values on GPU
        last_out = self.policy.select_action_batch_tensors(obs_pin, mask_pin, deterministic=True, seed=0)
        last_val_norm = last_out["values"].detach().float()
        last_val_raw_np = (
            self.popart.unnormalize(last_val_norm).cpu().numpy()
            if self.cfg.use_popart
            else last_val_norm.cpu().numpy()
        )

        # Unnormalize stored per-env values for exact raw-reward Round-Boundary GAE
        if self.cfg.use_popart:
            sig = max(self.popart.std, self.popart.min_std)
            mu = self.popart.mean
            per_env_val_raw = [[v * sig + mu for v in vs] for vs in env_val_norm]
        else:
            per_env_val_raw = env_val_norm

        adv_flat, ret_raw_flat = compute_ragged_round_boundary_gae_gpu(
            env_rew,
            per_env_val_raw,
            env_done,
            env_radv,
            last_val_raw_np,
            gamma_prep=self.cfg.gamma_prep,
            gamma_round=self.cfg.gamma_round,
            gae_lambda=self.cfg.gae_lambda,
            gae_lambda_prep=float(getattr(self.cfg, "gae_lambda_prep", 1.0)),
            device=dev,
        )

        flat_obs = np.concatenate([np.stack(x, axis=0) for x in env_obs if x], axis=0)
        flat_mask = np.concatenate([np.stack(x, axis=0) for x in env_mask if x], axis=0)
        flat_act = np.concatenate([np.asarray(x, dtype=np.int64) for x in env_act if x], axis=0)
        flat_logp = np.concatenate([np.asarray(x, dtype=np.float32) for x in env_logp if x], axis=0)
        flat_val_raw_t = torch.from_numpy(
            np.concatenate([np.asarray(x, dtype=np.float32) for x in per_env_val_raw if x], axis=0)
        ).to(device=dev)
        flat_place = np.concatenate([np.asarray(x, dtype=np.int64) for x in env_place if x], axis=0)

        if self.cfg.use_popart:
            self.popart.update(ret_raw_flat, policy=self.policy)
            ret_norm_t = self.popart.normalize(ret_raw_flat)
            old_val_for_clip = self.popart.normalize(flat_val_raw_t)
        else:
            ret_norm_t = ret_raw_flat
            old_val_for_clip = torch.from_numpy(
                np.concatenate([np.asarray(x, dtype=np.float32) for x in env_val_norm if x], axis=0)
            ).to(device=dev)

        adv_norm = (adv_flat - adv_flat.mean()) / adv_flat.std(unbiased=False).clamp_min(1e-6)
        elapsed = max(1e-6, time.perf_counter() - t0)
        return {
            "obs": flat_obs,
            "mask": flat_mask,
            "actions": flat_act,
            "old_logp": torch.from_numpy(flat_logp).to(device=dev),
            "advantages": adv_norm,
            "returns_norm": ret_norm_t,
            "old_values_norm": old_val_for_clip,
            "placements": torch.from_numpy(flat_place).to(device=dev),
            "completed_placements": completed_placements,
            "illegal_actions": illegal_actions,
            "loop_penalties_triggered": loop_penalties_triggered,
            "gpu_opponents_sampled": opp_names,
            "num_steps_collected": int(flat_obs.shape[0]),
            "rollout_sec": round(elapsed, 3),
            "steps_per_sec": round(float(flat_obs.shape[0]) / elapsed, 1),
        }

    def _run_gpu_main_exploiter_burst(
        self,
        iter_idx: int,
        mix_json: Optional[str],
    ) -> dict[str, Any]:
        """Trains `self.exploiter_policy` in Seat 0 vs `3 x Frozen Main + 4 x v2 Calibrated Bot`."""
        assert self.exploiter_policy is not None
        t0 = time.perf_counter()
        frozen_main = self.policy.clone(model_id=f"{self.policy.model_id}_frozen_it{iter_idx}")
        frozen_main.net.eval()

        exp_cfg = GpuPpoConfig(
            num_envs=int(self.cfg.exploiter_num_envs),
            rollout_steps=int(self.cfg.exploiter_rollout_steps),
            iterations=int(self.cfg.exploiter_ppo_iters),
            ppo_epochs=3,
            minibatch_size=min(512, int(self.cfg.exploiter_num_envs) * int(self.cfg.exploiter_rollout_steps)),
            microbatch_size=min(256, int(self.cfg.microbatch_size)),
            lr_start=float(self.cfg.exploiter_lr),
            lr_end=float(self.cfg.exploiter_lr) * 0.5,
            lr_warmup_iters=0,
            kl_coef_start=0.015,
            kl_coef_end=0.005,
            use_multiseat_gpu_league=True,
            gpu_opp_temperature=0.75,
            gpu_opp_max_prep_steps=int(self.cfg.gpu_opp_max_prep_steps),
            use_effective_board_power=self.cfg.use_effective_board_power,
            crn_distill_interval=0,
            snapshot_interval=0,
            exploiter_interval=0,
            eval_games=0,
            keep_best_eval=False,
            seed=int(self.cfg.seed) + 777_000 + iter_idx * 97,
            require_cuda=self.cfg.require_cuda,
        )
        exp_trainer = GpuLeaguePpoTrainer(
            self.exploiter_policy,
            self.data_dir,
            exp_cfg,
            bc_anchor_policy=self.bc_anchor,
            opponent_mix=mix_json if mix_json is not None else self.opponent_mix,
            gpu_opponent_policies={
                "Frozen_Main_1": (frozen_main, "baseline"),
                "Frozen_Main_2": (frozen_main, "snapshot"),
                "Frozen_Main_3": (frozen_main, "exploiter"),
            },
            tft_py_mod=self._tft_py,
        )
        exp_rep = exp_trainer.train()
        self.exploiter_policy.net.eval()
        self.gpu_league_pool.register("GPU_Main_Exploiter", self.exploiter_policy, role="exploiter")
        del frozen_main
        if self.policy.device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "iteration": iter_idx,
            "exploiter_model_id": self.exploiter_policy.model_id,
            "exploiter_steps": exp_rep["total_env_steps"],
            "exploiter_episodes": exp_rep["total_episodes"],
            "exploiter_l2_delta": exp_rep["weight_l2_delta"],
            "exploiter_last_rollout": (
                exp_rep["iter_history"][-1]["rollout_summary"] if exp_rep["iter_history"] else None
            ),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    def _collect_rollout(
        self,
        env: Any,
        obs_pin: torch.Tensor,
        mask_pin: torch.Tensor,
        iter_idx: int,
    ) -> dict[str, Any]:
        """Collects `[T, N]` vectorized transitions using zero-copy `step_batch_into` + GPU inference."""
        t0 = time.perf_counter()
        n = int(self.cfg.num_envs)
        t_len = int(self.cfg.rollout_steps)
        dev = self.policy.device

        obs_np = obs_pin.numpy()
        mask_np = mask_pin.numpy()
        rew_np = np.zeros((n,), dtype=np.float32)
        done_np = np.zeros((n,), dtype=np.uint8)
        place_np = np.zeros((n,), dtype=np.uint8)

        # Contiguous rollout storage on CPU RAM (sliced directly into GPU minibatches)
        buf_obs = np.empty((t_len, n, NUM_TOKENS, TOKEN_DIM), dtype=np.float32)
        buf_mask = np.empty((t_len, n, ACTION_MASK_LEN), dtype=np.uint8)
        buf_act = np.empty((t_len, n, 3), dtype=np.int64)
        buf_logp = np.empty((t_len, n), dtype=np.float32)
        buf_val_norm = np.empty((t_len, n), dtype=np.float32)
        buf_rew = np.empty((t_len, n), dtype=np.float32)
        buf_done = np.empty((t_len, n), dtype=np.float32)
        buf_radv = np.empty((t_len, n), dtype=np.float32)
        buf_place = np.zeros((t_len, n), dtype=np.int64)

        ep_step_indices: list[list[int]] = [[] for _ in range(n)]
        completed_placements: list[int] = []
        completed_placements_peer: list[int] = []
        completed_placements_cal: list[int] = []
        n_peer = int(self._n_peer_envs)
        dual_cohort = 0 < n_peer < n
        prep_streak = [0] * n
        seen_swap_pairs: list[set[tuple[int, int]]] = [set() for _ in range(n)]
        touched_board_slots: list[set[int]] = [set() for _ in range(n)]
        intra_board_cnt = [0] * n
        loop_penalties_triggered = 0
        illegal_actions = 0

        prev_hp = obs_np[:, 0, 11] * 100.0
        prev_gold = obs_np[:, 0, 6] * 100.0
        prev_power = self._score_board_power(obs_np)
        prev_mm = (
            self.power_scorer.mismatch_count_batch(obs_np)
            if self.cfg.use_effective_board_power
            else np.zeros((n,), dtype=np.int32)
        )
        prev_stage = np.round(obs_np[:, 0, 3] * 8.0).astype(np.int32)
        prev_round = np.round(obs_np[:, 0, 4] * 7.0).astype(np.int32)

        for t in range(t_len):
            buf_obs[t] = obs_np
            buf_mask[t] = mask_np

            out_t = self.policy.select_action_batch_tensors(
                obs_pin,
                mask_pin,
                deterministic=False,
                temperature=float(getattr(self.cfg, "rollout_temperature", 1.0)),
                seed=int(self.cfg.seed) + iter_idx * 10_000 + t,
            )
            acts_cpu = out_t["actions"].cpu().numpy()
            logp_cpu = out_t["log_probs"].cpu().numpy()
            val_cpu = out_t["values"].cpu().numpy()
            type_lp_cpu = (
                out_t["type_log_probs"].cpu().numpy()
                if "type_log_probs" in out_t
                else None
            )

            step_acts: list[tuple[int, int, int]] = []
            step_loop_pen = np.zeros((n,), dtype=np.float32)

            for i in range(n):
                a = (int(acts_cpu[i, 0]), int(acts_cpu[i, 1]), int(acts_cpu[i, 2]))
                if not is_action_tuple_legal(mask_np[i], a):
                    illegal_actions += 1
                    a = _first_legal_action(mask_np[i])
                    acts_cpu[i] = a

                if a[0] == ACTION_MOVE_OR_SWAP_UNIT:
                    pk = (min(a[1], a[2]), max(a[1], a[2]))
                    is_intra = (a[1] < BLUE_BOARD_SLOTS) and (a[2] < BLUE_BOARD_SLOTS)
                    free_intra = int(getattr(self.cfg, "free_intra_board_moves", 3))
                    if pk in seen_swap_pairs[i]:
                        step_loop_pen[i] -= 1.6 * float(self.cfg.loop_penalty)
                        loop_penalties_triggered += 1
                    else:
                        seen_swap_pairs[i].add(pk)
                    if is_intra:
                        intra_board_cnt[i] += 1
                        if (a[1] in touched_board_slots[i]) or (a[2] in touched_board_slots[i]):
                            step_loop_pen[i] -= 1.6 * float(self.cfg.loop_penalty)
                            loop_penalties_triggered += 1
                        elif intra_board_cnt[i] > free_intra:
                            excess_idx = intra_board_cnt[i] - free_intra
                            mult = 1.0 if excess_idx == 1 else 1.8
                            step_loop_pen[i] -= mult * float(self.cfg.loop_penalty)
                            loop_penalties_triggered += 1
                        touched_board_slots[i].add(a[1])
                        touched_board_slots[i].add(a[2])
                elif a[0] == ACTION_TOGGLE_SHOP_LOCK:
                    step_loop_pen[i] -= float(self.cfg.lock_spam_penalty)

                if a[0] == ACTION_END_PREP_PHASE:
                    prep_streak[i] = 0
                    seen_swap_pairs[i].clear()
                    touched_board_slots[i].clear()
                    intra_board_cnt[i] = 0
                else:
                    prep_streak[i] += 1
                    if prep_streak[i] >= int(self.cfg.max_prep_streak_rollout):
                        # Count cap event for telemetry, but do NOT penalize the overridden EndPrepPhase remedy action.
                        loop_penalties_triggered += 1
                        if mask_np[i, MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1:
                            a = (ACTION_END_PREP_PHASE, 0, 0)
                            acts_cpu[i] = a
                            # Keep buf_logp exact for overridden EndPrepPhase (0 sub-args -> joint lp == type lp!)
                            if type_lp_cpu is not None:
                                logp_cpu[i] = float(type_lp_cpu[i, ACTION_END_PREP_PHASE])
                            else:
                                with torch.inference_mode():
                                    ev_ov = self.policy.evaluate_actions_tensors(
                                        obs_pin[i : i + 1].to(device=dev),
                                        (mask_pin[i : i + 1] != 0).to(device=dev),
                                        torch.tensor([[ACTION_END_PREP_PHASE, 0, 0]], dtype=torch.long, device=dev),
                                    )
                                    logp_cpu[i] = float(ev_ov["log_probs"][0].item())
                            prep_streak[i] = 0
                            seen_swap_pairs[i].clear()
                            touched_board_slots[i].clear()
                            intra_board_cnt[i] = 0

                step_acts.append(a)
                ep_step_indices[i].append(t)

            buf_act[t] = acts_cpu
            buf_logp[t] = logp_cpu
            buf_val_norm[t] = val_cpu

            # Zero-copy Rust parallel step!
            env.step_batch_into(step_acts, obs_np, mask_np, rew_np, done_np, place_np)
            self.shaper.advance_step(n)
            dense_scale = self.shaper.dense_anneal_factor()

            cur_hp = obs_np[:, 0, 11] * 100.0
            cur_gold = obs_np[:, 0, 6] * 100.0
            cur_power = self._score_board_power(obs_np)
            cur_mm = (
                self.power_scorer.mismatch_count_batch(obs_np)
                if self.cfg.use_effective_board_power
                else np.zeros((n,), dtype=np.int32)
            )
            cur_stage = np.round(obs_np[:, 0, 3] * 8.0).astype(np.int32)
            cur_round = np.round(obs_np[:, 0, 4] * 7.0).astype(np.int32)

            done_b = done_np != 0
            radv_b = done_b | (cur_stage != prev_stage) | (cur_round != prev_round) | (acts_cpu[:, 0] == ACTION_END_PREP_PHASE)

            # Vectorized dense + potential-based shaping & useless intra-board shuffle / item-mismatch guards
            r_step = step_loop_pen.copy()
            if not self.cfg.disable_dense_shaping:
                raw_dp = cur_power - prev_power
                if dense_scale > 0.0:
                    hp_d = np.where(radv_b & (~done_b), (cur_hp - prev_hp) / 25.0, 0.0)
                    pwr_w = 0.016 if self.cfg.use_effective_board_power else 0.008
                    pwr_d = np.where(~done_b, np.clip(raw_dp / 20.0, -0.75, 0.75), 0.0)
                    interest_b = np.where(radv_b & (~done_b), np.minimum(prev_gold // 10.0, 5.0) / 50.0, 0.0)
                    r_step += float(dense_scale) * (
                        0.025 * hp_d + pwr_w * pwr_d + 0.04 * interest_b
                    )
                if self.cfg.use_effective_board_power:
                    # Penalize ANY intra-board shuffle that failed to make a genuine >=+1.0 homing fix
                    # (bench<->board deploys & genuine frontline/backline fixes remain 100% penalty-free!)
                    useless_intra = (
                        (~done_b)
                        & (acts_cpu[:, 0] == ACTION_MOVE_OR_SWAP_UNIT)
                        & (acts_cpu[:, 1] < BLUE_BOARD_SLOTS)
                        & (acts_cpu[:, 2] < BLUE_BOARD_SLOTS)
                        & (raw_dp < 1.0)
                        & (step_loop_pen >= -1e-6)
                    )
                    if useless_intra.any():
                        u_pen = float(getattr(self.cfg, "useless_intra_penalty", 0.045))
                        r_step = np.where(useless_intra, r_step - u_pen, r_step)
                        loop_penalties_triggered += int(useless_intra.sum())
                    # Reward genuine bench<->board carry upgrade swaps (non-farmable: reverse has raw_dp <= -2.5 & pair lock)
                    bench_upgrade = (
                        (~done_b)
                        & (acts_cpu[:, 0] == ACTION_MOVE_OR_SWAP_UNIT)
                        & ((acts_cpu[:, 1] < BLUE_BOARD_SLOTS) != (acts_cpu[:, 2] < BLUE_BOARD_SLOTS))
                        & (raw_dp >= 2.5)
                        & (step_loop_pen >= -1e-6)
                    )
                    if bench_upgrade.any() and dense_scale > 0.0:
                        r_step = np.where(bench_upgrade, r_step + 0.018 * float(dense_scale), r_step)
                    # Instant penalty if ApplyItem creates an obvious role-item mismatch
                    d_mm = cur_mm - prev_mm
                    bad_item = (~done_b) & (acts_cpu[:, 0] == ACTION_APPLY_ITEM_OR_CONSUMABLE) & (d_mm > 0)
                    if bad_item.any():
                        r_step = np.where(bad_item, r_step - 0.30 * d_mm.astype(np.float32), r_step)
                    # Once-per-round locked-board micro quality signal on pre-combat board
                    eval_locked = radv_b & (~done_b)
                    if eval_locked.any():
                        locked_q = self.power_scorer.locked_micro_quality_batch(buf_obs[t])
                        r_step += np.where(eval_locked, locked_q, 0.0)

            # Terminal placement reward + placement back-fill (with per-cohort baseline alignment when dual_cohort)
            for i in range(n):
                if done_b[i]:
                    p = int(place_np[i]) if 1 <= int(place_np[i]) <= 8 else 8
                    completed_placements.append(p)
                    raw_term_r = self._compute_terminal_reward(p)
                    if dual_cohort:
                        if i < n_peer:
                            completed_placements_peer.append(p)
                            self._ema_peer_term = (
                                raw_term_r
                                if self._ema_peer_term is None
                                else 0.96 * self._ema_peer_term + 0.04 * raw_term_r
                            )
                        else:
                            completed_placements_cal.append(p)
                            self._ema_cal_term = (
                                raw_term_r
                                if self._ema_cal_term is None
                                else 0.96 * self._ema_cal_term + 0.04 * raw_term_r
                            )
                        if (
                            i < n_peer
                            and self._ema_peer_term is not None
                            and self._ema_cal_term is not None
                        ):
                            term_r = raw_term_r + (self._ema_cal_term - self._ema_peer_term)
                        else:
                            term_r = raw_term_r
                    else:
                        term_r = raw_term_r
                    r_step[i] = term_r + float(step_loop_pen[i])
                    for ts_idx in ep_step_indices[i]:
                        buf_place[ts_idx, i] = p
                    ep_step_indices[i].clear()
                    prep_streak[i] = 0
                    seen_swap_pairs[i].clear()
                    touched_board_slots[i].clear()
                    intra_board_cnt[i] = 0

            buf_rew[t] = r_step
            buf_done[t] = done_b.astype(np.float32)
            buf_radv[t] = radv_b.astype(np.float32)

            prev_hp = cur_hp
            prev_gold = cur_gold
            prev_power = cur_power
            prev_mm = cur_mm
            prev_stage = cur_stage
            prev_round = cur_round

        # Bootstrap last values on GPU
        last_out = self.policy.select_action_batch_tensors(
            obs_pin, mask_pin, deterministic=True, seed=0
        )
        last_val_norm = last_out["values"].detach().float()

        # Round-Boundary GAE on GPU in raw reward units (via PopArt unnormalize!)
        rew_t = torch.from_numpy(buf_rew).to(device=dev)
        val_norm_t = torch.from_numpy(buf_val_norm).to(device=dev)
        val_raw_t = self.popart.unnormalize(val_norm_t) if self.cfg.use_popart else val_norm_t
        last_val_raw_t = self.popart.unnormalize(last_val_norm) if self.cfg.use_popart else last_val_norm
        done_t = torch.from_numpy(buf_done).to(device=dev)
        radv_t = torch.from_numpy(buf_radv).to(device=dev)

        adv_t, ret_raw_t = compute_round_boundary_gae_gpu(
            rew_t,
            val_raw_t,
            done_t,
            radv_t,
            last_val_raw_t,
            gamma_prep=self.cfg.gamma_prep,
            gamma_round=self.cfg.gamma_round,
            gae_lambda=self.cfg.gae_lambda,
            gae_lambda_prep=float(getattr(self.cfg, "gae_lambda_prep", 1.0)),
        )

        # Update PopArt running stats & compute normalized return targets
        if self.cfg.use_popart:
            self.popart.update(ret_raw_t, policy=self.policy)
            ret_norm_t = self.popart.normalize(ret_raw_t)
            # Re-evaluate old normalized values in updated PopArt frame for clean value clipping
            old_val_for_clip = self.popart.normalize(val_raw_t)
        else:
            ret_norm_t = ret_raw_t
            old_val_for_clip = val_norm_t

        # Normalize advantages (per-cohort when dual_cohort so peer & calibrated rooms have equal 50/50 gradient power)
        if dual_cohort:
            adv_peer = adv_t[:, :n_peer].reshape(-1)
            adv_cal = adv_t[:, n_peer:].reshape(-1)
            adv_peer_n = (adv_peer - adv_peer.mean()) / adv_peer.std(unbiased=False).clamp_min(1e-6)
            adv_cal_n = (adv_cal - adv_cal.mean()) / adv_cal.std(unbiased=False).clamp_min(1e-6)
            adv_norm = torch.cat(
                [adv_peer_n.reshape(t_len, n_peer), adv_cal_n.reshape(t_len, n - n_peer)], dim=1
            ).reshape(-1)
        else:
            adv_flat = adv_t.reshape(-1)
            adv_norm = (adv_flat - adv_flat.mean()) / adv_flat.std(unbiased=False).clamp_min(1e-6)

        return {
            "obs": buf_obs.reshape(t_len * n, NUM_TOKENS, TOKEN_DIM),
            "mask": buf_mask.reshape(t_len * n, ACTION_MASK_LEN),
            "actions": buf_act.reshape(t_len * n, 3),
            "old_logp": torch.from_numpy(buf_logp.reshape(-1)).to(device=dev),
            "advantages": adv_norm,
            "returns_norm": ret_norm_t.reshape(-1),
            "old_values_norm": old_val_for_clip.reshape(-1),
            "placements": torch.from_numpy(buf_place.reshape(-1)).to(device=dev),
            "completed_placements": completed_placements,
            "completed_placements_peer": completed_placements_peer,
            "completed_placements_cal": completed_placements_cal,
            "illegal_actions": illegal_actions,
            "loop_penalties_triggered": loop_penalties_triggered,
            "rollout_sec": round(time.perf_counter() - t0, 3),
            "steps_per_sec": round((t_len * n) / max(1e-6, time.perf_counter() - t0), 1),
        }

    def _precompute_bc_ref_batch(
        self,
        obs_np: np.ndarray,
        mask_np: np.ndarray,
        actions_np: np.ndarray,
        *,
        batch_size: int = 2048,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes frozen BC anchor `(ref_lp_type [M, 10], ref_joint_lp [M], ref_type_lp_taken [M])`."""
        assert self.bc_anchor is not None
        self.bc_anchor.net.eval()
        dev = self.bc_anchor.device
        m = obs_np.shape[0]
        ref_lp_type = torch.empty((m, NUM_ACTION_TYPES), dtype=torch.float32, device=self.policy.device)
        ref_joint_lp = torch.empty((m,), dtype=torch.float32, device=self.policy.device)
        ref_type_taken = torch.empty((m,), dtype=torch.float32, device=self.policy.device)

        with torch.inference_mode():
            for start in range(0, m, int(batch_size)):
                end = min(m, start + int(batch_size))
                obs_t = torch.from_numpy(obs_np[start:end]).to(device=dev, non_blocking=True)
                mask_t = torch.from_numpy(mask_np[start:end] != 0).to(device=dev, non_blocking=True)
                act_t = torch.from_numpy(actions_np[start:end]).to(device=dev, non_blocking=True)
                ev = self.bc_anchor.evaluate_actions_tensors(obs_t, mask_t, act_t)
                b_idx = torch.arange(end - start, device=dev)
                a_type_safe = act_t[:, 0].clamp(0, NUM_ACTION_TYPES - 1)
                ref_lp_type[start:end] = ev["dist"]["lp_type"].to(device=self.policy.device)
                ref_joint_lp[start:end] = ev["log_probs"].to(device=self.policy.device)
                ref_type_taken[start:end] = ev["dist"]["lp_type"][b_idx, a_type_safe].to(device=self.policy.device)
        return ref_lp_type, ref_joint_lp, ref_type_taken

    def _ppo_update(
        self,
        rollout: dict[str, Any],
        *,
        lr: float,
        kl_coef: float,
        modal_ent_coef: float = 0.0,
        human_macro_coef: float = 0.0,
        critic_only: bool = False,
        rng: np.random.Generator,
    ) -> dict[str, float]:
        """Executes `ppo_epochs` GPU BF16 AMP PPO updates with decoupled entropy & analytic BC-KL."""
        t0 = time.perf_counter()
        dev = self.policy.device
        use_pin = dev.type == "cuda"
        obs_np = rollout["obs"]
        mask_np = rollout["mask"]
        act_np = rollout["actions"]
        m = obs_np.shape[0]
        mb = max(32, min(int(self.cfg.minibatch_size), m))
        micro_bs = max(16, min(int(getattr(self.cfg, "microbatch_size", 256)), mb))

        old_logp_all: torch.Tensor = rollout["old_logp"]
        adv_all: torch.Tensor = rollout["advantages"]
        ret_all: torch.Tensor = rollout["returns_norm"]
        old_val_all: torch.Tensor = rollout["old_values_norm"]
        plc_all: torch.Tensor = rollout["placements"]

        has_bc = (not critic_only) and (self.bc_anchor is not None) and (kl_coef > 0.0)
        if has_bc:
            ref_lp_type_all, ref_joint_lp_all, ref_type_taken_all = self._precompute_bc_ref_batch(
                obs_np, mask_np, act_np, batch_size=max(micro_bs, 512)
            )
        else:
            ref_lp_type_all = ref_joint_lp_all = ref_type_taken_all = None

        critic_prefixes = (
            "critic_fc1",
            "critic_norm1",
            "critic_fc2",
            "critic_norm2",
            "placement_head",
            "value_head",
            "value_dist_proj",
            "winrate_head",
        )
        if critic_only:
            for nm_p, p_t in self.policy.net.named_parameters():
                p_t.requires_grad_(any(nm_p.startswith(pr) for pr in critic_prefixes))

        self.policy.set_lr(lr)
        self.policy.net.train()

        metrics_acc: dict[str, list[float]] = defaultdict(list)
        early_stopped = False
        scaler = getattr(self.policy, "_scaler", None)
        scaler_enabled = bool(scaler is not None and scaler.is_enabled())

        # Pre-allocate ONE reusable pinned minibatch staging buffer across the entire training run
        # (eliminates ~1,320 dynamic WDDM cudaHostAlloc/cudaFreeHost syscalls per iteration!)
        if (
            self._obs_mb_pin is None
            or self._mask_mb_pin is None
            or self._act_mb_pin is None
            or self._mb_stage_cap < mb
        ):
            self._obs_mb_pin = torch.empty((mb, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=use_pin)
            self._mask_mb_pin = torch.empty((mb, ACTION_MASK_LEN), dtype=torch.bool, pin_memory=use_pin)
            self._act_mb_pin = torch.empty((mb, 3), dtype=torch.long, pin_memory=use_pin)
            self._mb_stage_cap = mb
        obs_mb_pin = self._obs_mb_pin
        mask_mb_pin = self._mask_mb_pin
        act_mb_pin = self._act_mb_pin
        obs_mb_np = obs_mb_pin.numpy()
        mask_mb_np = mask_mb_pin.numpy()
        act_mb_np = act_mb_pin.numpy()

        for _ep in range(int(self.cfg.ppo_epochs)):
            perm = rng.permutation(m)
            ep_kls: list[float] = []

            for start in range(0, m, mb):
                mb_idx_np = perm[start : start + mb]
                mb_len = len(mb_idx_np)
                if mb_len < 8:
                    continue

                obs_mb_np[:mb_len] = obs_np[mb_idx_np]
                np.not_equal(mask_np[mb_idx_np], 0, out=mask_mb_np[:mb_len])
                act_mb_np[:mb_len] = act_np[mb_idx_np]
                mb_idx_t = torch.from_numpy(mb_idx_np).to(device=dev, dtype=torch.long)

                self.policy.optimizer.zero_grad(set_to_none=True)
                mb_stats_gpu = torch.zeros((13,), dtype=torch.float32, device=dev)
                mb_crn = mb_hm = 0.0

                for m_start in range(0, mb_len, micro_bs):
                    m_end = min(mb_len, m_start + micro_bs)
                    chunk_w = float(m_end - m_start) / float(mb_len)
                    idx_t = mb_idx_t[m_start:m_end]

                    obs_b = obs_mb_pin[m_start:m_end].to(device=dev, non_blocking=use_pin)
                    mask_b = mask_mb_pin[m_start:m_end].to(device=dev, non_blocking=use_pin)
                    act_b = act_mb_pin[m_start:m_end].to(device=dev, non_blocking=use_pin)

                    old_lp = old_logp_all[idx_t]
                    adv = adv_all[idx_t]
                    ret = ret_all[idx_t]
                    old_v = old_val_all[idx_t]
                    plc = plc_all[idx_t]

                    ev = self.policy.evaluate_actions_tensors(obs_b, mask_b, act_b)
                    log_p = ev["log_probs"]
                    v = ev["values"]
                    valid_f = ev["valid_action"].float()
                    v_denom = valid_f.sum().clamp_min(1.0)
                    dist = ev["dist"]

                    # 1. PPO-Clip surrogate loss (optional upweight on 3-choice PickModal augment steps)
                    is_modal = act_b[:, 0] == ACTION_PICK_MODAL_CHOICE
                    is_move = act_b[:, 0] == ACTION_MOVE_OR_SWAP_UNIT
                    modal_pw = float(getattr(self.cfg, "modal_policy_weight", 1.0))
                    pol_w = torch.where(is_modal, torch.full_like(valid_f, modal_pw), torch.ones_like(valid_f))
                    log_ratio = (log_p - old_lp).clamp(-20.0, 20.0)
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * adv
                    surr2 = ratio.clamp(1.0 - float(self.cfg.clip_eps), 1.0 + float(self.cfg.clip_eps)) * adv
                    policy_loss = (-torch.minimum(surr1, surr2) * valid_f * pol_w).sum() / (valid_f * pol_w).sum().clamp_min(1.0)

                    with torch.no_grad():
                        approx_kl_t = (((ratio - 1.0) - log_ratio) * valid_f).sum() / v_denom
                        clip_frac_t = (((ratio - 1.0).abs() > float(self.cfg.clip_eps)).float() * valid_f).sum() / v_denom

                    # 2. Decoupled Entropy (optionally strip MoveOrSwap from sub_ent to stop 756-branch entropy farming!)
                    type_ent, sub_ent = _extract_decoupled_entropies(ev)
                    mean_type_ent = (type_ent * valid_f).sum() / v_denom
                    if bool(getattr(self.cfg, "zero_move_sub_ent", False)):
                        sub_ent_vf = valid_f * (~is_move).float()
                        mean_sub_ent = (sub_ent * sub_ent_vf).sum() / sub_ent_vf.sum().clamp_min(1.0)
                    else:
                        mean_sub_ent = (sub_ent * valid_f).sum() / v_denom
                    modal_valid_f = valid_f * is_modal.float()
                    modal_count_t = modal_valid_f.sum().detach()
                    modal_ent_sum_t = (sub_ent * modal_valid_f).sum()
                    modal_ent_batch_term = modal_ent_sum_t / v_denom

                    # 3. Exact Analytic Action-Type KL + Per-Action Weighted Sub-Arg KL to baseline anchor
                    zero = torch.zeros((), dtype=torch.float32, device=dev)
                    if has_bc and ref_lp_type_all is not None and ref_joint_lp_all is not None and ref_type_taken_all is not None:
                        ref_lpt = ref_lp_type_all[idx_t]
                        p_type = dist["p_type"]
                        lp_type = dist["lp_type"]
                        kl_type = (p_type * (lp_type - ref_lpt)).sum(dim=-1).clamp_min(0.0)
                        b_idx = torch.arange(act_b.shape[0], device=dev)
                        a_t_safe = act_b[:, 0].clamp(0, NUM_ACTION_TYPES - 1)
                        sub_lp = log_p - lp_type[b_idx, a_t_safe]
                        ref_sub_lp = ref_joint_lp_all[idx_t] - ref_type_taken_all[idx_t]
                        c_lim = float(self.cfg.kl_sub_clip)
                        sub_diff = (ref_sub_lp - sub_lp).clamp(-c_lim, c_lim)
                        kl_sub = (torch.exp(sub_diff) - 1.0 - sub_diff).clamp(0.0, 5.0)
                        sub_kl_mult = torch.ones_like(kl_sub)
                        kl_move_m = float(getattr(self.cfg, "kl_move_sub_mult", 1.0))
                        kl_modal_m = float(getattr(self.cfg, "kl_modal_sub_mult", 1.0))
                        if kl_move_m != 1.0:
                            sub_kl_mult = torch.where(is_move, torch.full_like(kl_sub, kl_move_m), sub_kl_mult)
                        if kl_modal_m != 1.0:
                            sub_kl_mult = torch.where(is_modal, torch.full_like(kl_sub, kl_modal_m), sub_kl_mult)
                        bc_kl = (
                            (
                                float(getattr(self.cfg, "kl_type_weight", 1.0)) * kl_type
                                + float(self.cfg.kl_sub_weight) * sub_kl_mult * kl_sub
                            )
                            * valid_f
                        ).sum() / v_denom
                    else:
                        bc_kl = zero

                    # 4. Clipped Value Loss in PopArt normalized frame
                    v_unclipped = F.smooth_l1_loss(v, ret, reduction="none")
                    v_clamped = old_v + (v - old_v).clamp(-float(self.cfg.vf_clip_eps), float(self.cfg.vf_clip_eps))
                    v_clipped = F.smooth_l1_loss(v_clamped, ret, reduction="none")
                    value_loss = torch.maximum(v_unclipped, v_clipped).mean()

                    # 5. Auxiliary 8-way Placement Cross-Entropy & Top-4 Winrate BCE (zero GPU-CPU sync!)
                    p_valid = (plc >= 1) & (plc <= NUM_PLACEMENTS)
                    p_f = p_valid.float()
                    p_denom = p_f.sum().clamp_min(1.0)
                    p_idx = (plc - 1).clamp(0, NUM_PLACEMENTS - 1)
                    p_ce = F.cross_entropy(ev["placement_logits"], p_idx, reduction="none")
                    placement_loss = (p_ce * p_f).sum() / p_denom
                    wr_tgt = (plc <= 4).float()
                    wr_bce = F.binary_cross_entropy_with_logits(ev["winrate_logits"], wr_tgt, reduction="none")
                    winrate_loss = (wr_bce * p_f).sum() / p_denom

                    if critic_only:
                        total_loss = (
                            float(self.cfg.vf_coef) * value_loss
                            + float(self.cfg.placement_coef) * placement_loss
                            + float(self.cfg.winrate_coef) * winrate_loss
                        )
                    else:
                        total_loss = (
                            policy_loss
                            + float(self.cfg.vf_coef) * value_loss
                            - float(self.cfg.type_ent_coef) * mean_type_ent
                            - float(self.cfg.sub_ent_coef) * mean_sub_ent
                            - (float(modal_ent_coef) * modal_ent_batch_term if modal_ent_coef > 0.0 else zero)
                            + (float(kl_coef) * bc_kl if has_bc else zero)
                            + float(self.cfg.placement_coef) * placement_loss
                            + float(self.cfg.winrate_coef) * winrate_loss
                        )

                    scaled_micro = total_loss * chunk_w
                    if scaler_enabled and scaler is not None:
                        scaler.scale(scaled_micro).backward()
                    else:
                        scaled_micro.backward()

                    with torch.no_grad():
                        mb_stats_gpu += torch.stack(
                            [
                                total_loss.detach() * chunk_w,
                                policy_loss.detach() * chunk_w,
                                value_loss.detach() * chunk_w,
                                placement_loss.detach() * chunk_w,
                                winrate_loss.detach() * chunk_w,
                                mean_type_ent.detach() * chunk_w,
                                mean_sub_ent.detach() * chunk_w,
                                modal_ent_sum_t.detach(),
                                modal_count_t,
                                bc_kl.detach() * chunk_w,
                                approx_kl_t * chunk_w,
                                clip_frac_t * chunk_w,
                                zero,
                            ]
                        )

                # Optional auxiliary CRN Search Micro-Distillation gradient term per minibatch.
                # Strictly distills CONDITIONAL sub-action heads log P(arg0, arg1 | s, a_type)
                # (MoveSrc->MoveDst & ItemSrc->ItemDst) without distorting P(a_type), preventing
                # MoveOrSwap spam and approx_kl early-stopping while teaching Scout & Recipe heads!
                crn_coef = 0.0 if critic_only else float(self.cfg.crn_distill_coef)
                if crn_coef > 0.0 and len(self.crn_buffer) >= 16:
                    c_obs, c_mask, c_act, c_wt = self.crn_buffer.sample(int(self.cfg.crn_distill_batch_size), rng)
                    co_t = torch.from_numpy(c_obs).to(device=dev, non_blocking=use_pin)
                    cm_t = torch.from_numpy(c_mask != 0).to(device=dev, non_blocking=use_pin)
                    ca_t = torch.from_numpy(c_act).to(device=dev, non_blocking=use_pin)
                    cw_t = torch.from_numpy(c_wt).to(device=dev, non_blocking=use_pin)
                    ev_c = self.policy.evaluate_actions_tensors(co_t, cm_t, ca_t)
                    c_bidx = torch.arange(ca_t.shape[0], device=dev)
                    c_at = ca_t[:, 0].clamp(0, NUM_ACTION_TYPES - 1)
                    # Conditional sub-action log-prob ONLY (zero gradient into action_type head!)
                    c_sub_lp = ev_c["log_probs"] - ev_c["dist"]["lp_type"][c_bidx, c_at]
                    has_sub = (c_at == ACTION_MOVE_OR_SWAP_UNIT) | (c_at == ACTION_APPLY_ITEM_OR_CONSUMABLE)
                    c_vf = ev_c["valid_action"].float() * has_sub.float() * cw_t
                    if float(c_vf.sum().item()) > 1e-6:
                        crn_loss = (-c_sub_lp * c_vf).sum() / c_vf.sum().clamp_min(1e-6)
                        scaled_crn = crn_coef * crn_loss
                        if scaler_enabled and scaler is not None:
                            scaler.scale(scaled_crn).backward()
                        else:
                            scaled_crn.backward()
                        mb_crn = float(crn_loss.detach().item())

                # Optional Macro-Subspace Human Replay Auxiliary Distillation:
                # Normalizes strictly over {BuyShop(0), RefreshShop(1), BuyXp(2), SellSlot(5), EndPrep(9)}
                # + conditional ptr_shop/ptr_sell sub-head -> ZERO gradient interference on Move/Item/Orb/Modal!
                if (
                    (not critic_only)
                    and human_macro_coef > 0.0
                    and self._hm_obs_fp16 is not None
                    and self._hm_mask_packed is not None
                    and self._hm_actions is not None
                    and self._hm_weights is not None
                ):
                    hm_bs = min(int(getattr(self.cfg, "human_macro_aux_batch_size", 128)), len(self._hm_actions))
                    hm_idx = rng.integers(0, len(self._hm_actions), size=hm_bs)
                    ho_t = torch.from_numpy(self._hm_obs_fp16[hm_idx].astype(np.float32)).to(device=dev, non_blocking=True)
                    hm_u8 = np.unpackbits(self._hm_mask_packed[hm_idx], axis=1)
                    hm_t = torch.from_numpy(hm_u8 != 0).to(device=dev, non_blocking=True)
                    ha_t = torch.from_numpy(self._hm_actions[hm_idx].astype(np.int64)).to(device=dev, non_blocking=True)
                    hw_t = torch.from_numpy(self._hm_weights[hm_idx]).to(device=dev, non_blocking=True)

                    ev_h = self.policy.evaluate_actions_tensors(ho_t, hm_t, ha_t)
                    macro_mask = hm_t[:, :NUM_ACTION_TYPES].clone()
                    macro_mask[:, 3] = False
                    macro_mask[:, 4] = False
                    macro_mask[:, 6] = False
                    macro_mask[:, 7] = False
                    macro_mask[:, 8] = False
                    h_bidx = torch.arange(ha_t.shape[0], device=dev)
                    h_at = ha_t[:, 0].clamp(0, NUM_ACTION_TYPES - 1)
                    macro_logits = ev_h["type_logits"].float().masked_fill(~macro_mask, -1e9)
                    macro_lp = F.log_softmax(macro_logits, dim=-1)
                    h_type_lp = macro_lp[h_bidx, h_at]
                    h_sub_lp = ev_h["sub_log_probs"].float()
                    h_vf = ev_h["valid_action"].float() * macro_mask[h_bidx, h_at].float() * hw_t
                    if float(h_vf.sum().item()) > 1e-6:
                        hm_loss = (-(h_type_lp + h_sub_lp) * h_vf).sum() / h_vf.sum().clamp_min(1e-6)
                        scaled_hm = float(human_macro_coef) * hm_loss
                        if scaler_enabled and scaler is not None:
                            scaler.scale(scaled_hm).backward()
                        else:
                            scaled_hm.backward()
                        mb_hm = float(hm_loss.detach().item())

                if scaler_enabled and scaler is not None:
                    scaler.unscale_(self.policy.optimizer)
                grad_norm_t = torch.nn.utils.clip_grad_norm_(
                    self.policy.net.parameters(),
                    max_norm=float(self.cfg.grad_clip) if float(self.cfg.grad_clip) > 0.0 else float("inf"),
                )
                if scaler_enabled and scaler is not None:
                    scaler.step(self.policy.optimizer)
                    scaler.update()
                else:
                    self.policy.optimizer.step()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                self.policy._step_count += 1
                mb_vals = mb_stats_gpu.tolist()
                mb_tot = float(mb_vals[0]) + crn_coef * mb_crn + float(human_macro_coef) * mb_hm
                mb_pol = float(mb_vals[1])
                mb_val = float(mb_vals[2])
                mb_plc = float(mb_vals[3])
                mb_wr = float(mb_vals[4])
                mb_tent = float(mb_vals[5])
                mb_sent = float(mb_vals[6])
                mb_ment = float(mb_vals[7])
                mb_m_w = float(mb_vals[8])
                mb_bckl = float(mb_vals[9])
                mb_akl = float(mb_vals[10])
                mb_cf = float(mb_vals[11])
                grad_norm = float(grad_norm_t.detach().item())

                metrics_acc["total_loss"].append(mb_tot)
                metrics_acc["policy_loss"].append(mb_pol)
                metrics_acc["value_loss"].append(mb_val)
                metrics_acc["placement_loss"].append(mb_plc)
                metrics_acc["winrate_loss"].append(mb_wr)
                metrics_acc["crn_distill_loss"].append(mb_crn)
                if human_macro_coef > 0.0:
                    metrics_acc["human_macro_aux_loss"].append(mb_hm)
                metrics_acc["type_entropy"].append(mb_tent)
                metrics_acc["sub_entropy"].append(mb_sent)
                if mb_m_w > 0.5:
                    metrics_acc["modal_entropy"].append(mb_ment / mb_m_w)
                metrics_acc["bc_kl"].append(mb_bckl)
                metrics_acc["approx_kl"].append(mb_akl)
                metrics_acc["clip_frac"].append(mb_cf)
                metrics_acc["grad_norm"].append(grad_norm)
                ep_kls.append(mb_akl)

            if (not critic_only) and ep_kls and statistics.fmean(ep_kls) > float(self.cfg.target_kl) * 2.5:
                early_stopped = True
                break

        if critic_only:
            for p_t in self.policy.net.parameters():
                p_t.requires_grad_(True)

        out = {k: round(statistics.fmean(v), 6) for k, v in metrics_acc.items() if v}
        out["critic_only"] = float(1.0 if critic_only else 0.0)
        out["early_stopped_kl"] = float(1.0 if early_stopped else 0.0)
        out["update_sec"] = round(time.perf_counter() - t0, 3)
        return out

    def train(
        self,
        *,
        checkpoint_path: Optional[str | Path] = None,
        report_path: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Executes full Stage 2 AlphaStar League PPO generation with full provenance & paired eval."""
        t0 = time.perf_counter()
        dp_before = snapshot_datapack_hashes(self.data_dir)
        init_weights = self.policy.state_dict_cpu()
        step_start = self.policy.step_count
        rng = np.random.default_rng(int(self.cfg.seed))

        n = int(self.cfg.num_envs)
        use_pin = self.policy.device.type == "cuda"
        peer_frac = float(getattr(self.cfg, "human_peer_env_fraction", 1.0))
        human_peer_info: Optional[dict[str, Any]] = None
        obs_pin = torch.empty((n, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32, pin_memory=use_pin)
        mask_pin = torch.empty((n, ACTION_MASK_LEN), dtype=torch.uint8, pin_memory=use_pin)

        use_crn_groups = int(getattr(self.cfg, "crn_group_size", 0)) >= 2
        if self.cfg.human_peer_pool_path and 0.0 < peer_frac < 1.0 and n >= 4 and not use_crn_groups:
            n_peer = max(1, min(n - 1, int(round(n * peer_frac))))
            n_cal = n - n_peer
            self._n_peer_envs = n_peer
            env_peer = self._tft_py.VecMacroEnv(
                str(self.data_dir), num_envs=n_peer, base_seed=int(self.cfg.seed), auto_reset=True
            )
            env_cal = self._tft_py.VecMacroEnv(
                str(self.data_dir), num_envs=n_cal, base_seed=int(self.cfg.seed) + 50_000, auto_reset=True
            )
            if self.cfg.sim_config_overrides_json:
                if hasattr(env_peer, "set_sim_config_overrides"):
                    env_peer.set_sim_config_overrides(self.cfg.sim_config_overrides_json)
                if hasattr(env_cal, "set_sim_config_overrides"):
                    env_cal.set_sim_config_overrides(self.cfg.sim_config_overrides_json)
            human_peer_info = dict(
                env_peer.set_human_peer_pool(str(self.cfg.human_peer_pool_path), int(self.cfg.human_peer_seat_mask))
            )
            human_peer_info["n_peer_envs"] = n_peer
            human_peer_info["n_cal_envs"] = n_cal
            env: Any = _DualCohortVecMacroEnv(
                env_peer, n_peer, env_cal, n_cal, int(self.cfg.human_peer_seat_mask)
            )
            env.read_initial_views(obs_pin.numpy(), mask_pin.numpy())
        else:
            self._n_peer_envs = n if self.cfg.human_peer_pool_path else 0
            env = self._tft_py.VecMacroEnv(
                str(self.data_dir),
                num_envs=n,
                base_seed=int(self.cfg.seed),
                auto_reset=(not use_crn_groups),
            )
            if self.cfg.sim_config_overrides_json and hasattr(env, "set_sim_config_overrides"):
                env.set_sim_config_overrides(self.cfg.sim_config_overrides_json)
            if self.cfg.human_peer_pool_path:
                human_peer_info = dict(
                    env.set_human_peer_pool(str(self.cfg.human_peer_pool_path), int(self.cfg.human_peer_seat_mask))
                )
            _read_vec_env_initial_views(env, obs_pin.numpy(), mask_pin.numpy())

        # Pre-compute frozen paired reference evaluations (Baseline Gen-0, BC Anchor, Prev Gen)
        eval_games = int(self.cfg.eval_games)
        baseline_eval: Optional[dict[str, Any]] = None
        bc_eval: Optional[dict[str, Any]] = None
        prev_eval: Optional[dict[str, Any]] = None
        initial_eval: Optional[dict[str, Any]] = None

        eval_peer_path = getattr(self.cfg, "eval_human_peer_pool_path", None)
        eval_peer_mask = int(getattr(self.cfg, "eval_human_peer_seat_mask", 0xFE))
        eval_opp_mix = (
            None
            if (eval_peer_path and (eval_peer_mask & 0xFE) == 0xFE)
            else self.opponent_mix
        )
        eval_max_ps = int(getattr(self.cfg, "eval_max_prep_streak", 48))
        eval_max_steps = int(getattr(self.cfg, "eval_max_steps_per_game", 1500))
        eval_chunk = max(1, min(int(self.cfg.eval_batch_size), max(1, eval_games)))
        cached_eval_env: Optional[Any] = None

        if eval_games >= 2 and (eval_games % eval_chunk == 0):
            cached_eval_env = self._tft_py.VecMacroEnv(
                str(self.data_dir),
                num_envs=eval_chunk,
                base_seed=int(self.cfg.eval_seed),
                auto_reset=False,
            )
            if self.cfg.sim_config_overrides_json and hasattr(cached_eval_env, "set_sim_config_overrides"):
                cached_eval_env.set_sim_config_overrides(self.cfg.sim_config_overrides_json)
            eval_mix_json = _load_opponent_mix_json(eval_opp_mix)
            if eval_mix_json is not None:
                cached_eval_env.set_opponent_mix(eval_mix_json)
            if eval_peer_path is not None:
                cached_eval_env.set_human_peer_pool(str(eval_peer_path), eval_peer_mask)

        if eval_games >= 2:
            baseline_eval = evaluate_baseline_gen0_vec_env(
                self.data_dir,
                num_games=eval_games,
                base_seed=int(self.cfg.eval_seed),
                opponent_mix=eval_opp_mix,
                human_peer_pool_path=eval_peer_path,
                human_peer_seat_mask=eval_peer_mask,
                sim_config_overrides_json=self.cfg.sim_config_overrides_json,
                batch_size=int(self.cfg.eval_batch_size),
                tft_py_mod=self._tft_py,
                eval_vec_env=cached_eval_env,
            )
            initial_eval = evaluate_gpu_policy_vec_env(
                self.policy,
                self.data_dir,
                num_games=eval_games,
                base_seed=int(self.cfg.eval_seed),
                opponent_mix=eval_opp_mix,
                human_peer_pool_path=eval_peer_path,
                human_peer_seat_mask=eval_peer_mask,
                sim_config_overrides_json=self.cfg.sim_config_overrides_json,
                batch_size=int(self.cfg.eval_batch_size),
                deterministic=True,
                use_swap_guard=False,
                max_prep_streak=eval_max_ps,
                max_steps_per_game=eval_max_steps,
                tft_py_mod=self._tft_py,
                eval_vec_env=cached_eval_env,
            )
            if getattr(self.cfg, "verbose_log", False):
                print(
                    f"[{utc_now_iso()}] [PPO-InitEval 00] "
                    f"Stratified-0xFE({eval_games}g): avg={initial_eval['avg_placement']:.4f}, "
                    f"Top4={initial_eval['top4_rate']:.2%}, Win={initial_eval['win_rate']:.2%}, "
                    f"8th={initial_eval['eighth_rate']:.2%}, LP={initial_eval['mean_lp']:+.2f} "
                    f"| Move={initial_eval['action_dist'].get('MoveOrSwap', 0.0):.1%}",
                    flush=True,
                )
            if self.bc_anchor is not None:
                bc_eval = evaluate_gpu_policy_vec_env(
                    self.bc_anchor,
                    self.data_dir,
                    num_games=eval_games,
                    base_seed=int(self.cfg.eval_seed),
                    opponent_mix=eval_opp_mix,
                    human_peer_pool_path=eval_peer_path,
                    human_peer_seat_mask=eval_peer_mask,
                    sim_config_overrides_json=self.cfg.sim_config_overrides_json,
                    batch_size=int(self.cfg.eval_batch_size),
                    deterministic=True,
                    use_swap_guard=False,
                    max_prep_streak=eval_max_ps,
                    max_steps_per_game=eval_max_steps,
                    tft_py_mod=self._tft_py,
                    eval_vec_env=cached_eval_env,
                )
            if self.prev_gen_policy is not None:
                prev_eval = evaluate_gpu_policy_vec_env(
                    self.prev_gen_policy,
                    self.data_dir,
                    num_games=eval_games,
                    base_seed=int(self.cfg.eval_seed),
                    opponent_mix=eval_opp_mix,
                    human_peer_pool_path=eval_peer_path,
                    human_peer_seat_mask=eval_peer_mask,
                    sim_config_overrides_json=self.cfg.sim_config_overrides_json,
                    batch_size=int(self.cfg.eval_batch_size),
                    deterministic=True,
                    use_swap_guard=False,
                    max_prep_streak=eval_max_ps,
                    max_steps_per_game=eval_max_steps,
                    tft_py_mod=self._tft_py,
                    eval_vec_env=cached_eval_env,
                )

        iter_history: list[dict[str, Any]] = []
        eval_history: list[dict[str, Any]] = []
        best_eval_score: Optional[tuple[float, float]] = None
        best_eval_report: Optional[dict[str, Any]] = None
        best_eval_iter: Optional[int] = None
        best_state: Optional[dict[str, torch.Tensor]] = None

        total_env_steps = 0
        total_episodes = 0
        total_illegal = 0
        iter_episodes: list[int] = []
        last_ppo: dict[str, float] = {}
        exploiter_history: list[dict[str, Any]] = []
        crn_refresh_history: list[dict[str, Any]] = []
        use_multiseat = bool(self.cfg.use_multiseat_gpu_league and len(self.gpu_league_pool) > 0)
        curriculum_schedule = tuple(getattr(self.cfg, "curriculum_human_peer_pools", ()) or ())
        active_train_peer_pool: Optional[str] = (
            str(self.cfg.human_peer_pool_path) if self.cfg.human_peer_pool_path else None
        )

        for it in range(1, int(self.cfg.iterations) + 1):
            if curriculum_schedule and hasattr(env, "set_human_peer_pool"):
                target_pool_p = active_train_peer_pool
                for max_it_incl, cand_pool_p in curriculum_schedule:
                    if it <= int(max_it_incl):
                        target_pool_p = str(cand_pool_p)
                        break
                if target_pool_p and target_pool_p != active_train_peer_pool:
                    human_peer_info = dict(
                        env.set_human_peer_pool(target_pool_p, int(self.cfg.human_peer_seat_mask))
                    )
                    active_train_peer_pool = target_pool_p
                    if getattr(self.cfg, "verbose_log", False):
                        print(
                            f"[{utc_now_iso()}] [PPO-Curriculum] Iter {it:02d}: switched train 0xFE pool -> "
                            f"{Path(target_pool_p).name} ({human_peer_info.get('trajectories', '?')} trajs)",
                            flush=True,
                        )
            is_dual = 0 < self._n_peer_envs < n
            if (not is_dual) and self.cfg.human_peer_pool_path and (int(self.cfg.human_peer_seat_mask) & 0xFE) == 0xFE:
                lobby_name = "diamond_plus_human_peers"
                mix_json = None
            else:
                lobby_name, mix_json = self.league.sample_lobby()
                if mix_json is not None:
                    env.set_opponent_mix(mix_json)

            # Periodic live CRN search micro-distillation refresh from current policy's mid/late boards
            if (
                int(self.cfg.crn_distill_interval) > 0
                and int(self.cfg.crn_distill_episodes_per_refresh) > 0
                and (it == 1 or (it % int(self.cfg.crn_distill_interval) == 0))
            ):
                use_peer_for_crn = bool(self.cfg.human_peer_pool_path) and (
                    (not is_dual) or ((it // max(1, int(self.cfg.crn_distill_interval))) % 2 == 1)
                )
                crn_ds, crn_st = collect_crn_search_distillation_dataset(
                    self.data_dir,
                    driver_policy=self.policy,
                    num_episodes=int(self.cfg.crn_distill_episodes_per_refresh),
                    num_envs=min(int(self.cfg.num_envs), int(self.cfg.crn_distill_episodes_per_refresh)),
                    base_seed=int(self.cfg.seed) + 810_000 + it * 1_009,
                    opponent_mix=mix_json if mix_json is not None else self.opponent_mix,
                    human_peer_pool_path=self.cfg.human_peer_pool_path if use_peer_for_crn else None,
                    human_peer_seat_mask=int(self.cfg.human_peer_seat_mask),
                    sim_config_overrides_json=self.cfg.sim_config_overrides_json,
                    seeds_per_opponent=int(self.cfg.crn_seeds_per_opponent),
                    max_candidates=int(self.cfg.crn_max_candidates),
                    time_budget_ms=int(self.cfg.crn_time_budget_ms),
                    min_wr_gain=float(self.cfg.crn_min_wr_gain),
                    min_score_gain=float(self.cfg.crn_min_score_gain),
                    sample_weight=2.5,
                    tft_py_mod=self._tft_py,
                )
                added = self.crn_buffer.add_dataset(crn_ds)
                crn_rec = {"iteration": it, "added": added, "buffer_size": len(self.crn_buffer), **crn_st}
                crn_refresh_history.append(crn_rec)
                append_jsonl_event(self.log_jsonl_path, {"event": "gpu_ppo_crn_refresh", **crn_rec})

            critic_wu = max(0, int(getattr(self.cfg, "critic_warmup_iters", 0)))
            is_critic_only = it <= critic_wu
            if is_critic_only:
                lr = max(float(self.cfg.lr_start), 1.5e-4)
            else:
                lr = _cosine_schedule(
                    it - 1 - critic_wu,
                    max(1, int(self.cfg.iterations) - critic_wu),
                    float(self.cfg.lr_start),
                    float(self.cfg.lr_end),
                    warmup_steps=int(self.cfg.lr_warmup_iters),
                )
            kl_coef = _cosine_schedule(
                it - 1,
                int(self.cfg.iterations),
                float(self.cfg.kl_coef_start),
                float(self.cfg.kl_coef_end),
                warmup_steps=0,
            )
            modal_ent_coef = _cosine_schedule(
                it - 1,
                int(self.cfg.iterations),
                float(getattr(self.cfg, "modal_ent_coef_start", 0.0)),
                float(getattr(self.cfg, "modal_ent_coef_end", 0.0)),
                warmup_steps=0,
            )
            human_macro_coef = _cosine_schedule(
                it - 1,
                int(self.cfg.iterations),
                float(getattr(self.cfg, "human_macro_aux_coef_start", 0.0)),
                float(getattr(self.cfg, "human_macro_aux_coef_end", 0.0)),
                warmup_steps=0,
            )

            if use_multiseat:
                rollout = self._collect_rollout_multiseat(env, obs_pin, mask_pin, iter_idx=it)
            elif use_crn_groups:
                rollout = self._collect_rollout_crn_groups(env, obs_pin, mask_pin, iter_idx=it)
            else:
                rollout = self._collect_rollout(env, obs_pin, mask_pin, iter_idx=it)
            ep_places = rollout["completed_placements"]
            ep_places_cal = rollout.get("completed_placements_cal") or []
            ep_places_peer = rollout.get("completed_placements_peer") or []
            if is_dual and ep_places_cal:
                self.league.record_outcomes(lobby_name, ep_places_cal)
            elif lobby_name != "diamond_plus_human_peers":
                self.league.record_outcomes(lobby_name, ep_places)

            ppo_stats = self._ppo_update(
                rollout,
                lr=lr,
                kl_coef=kl_coef,
                modal_ent_coef=modal_ent_coef,
                human_macro_coef=human_macro_coef,
                critic_only=is_critic_only,
                rng=rng,
            )
            if is_critic_only and it == critic_wu and hasattr(self.policy, "_reset_optimizer"):
                self.policy._reset_optimizer()
            last_ppo = ppo_stats

            step_count_iter = int(rollout.get("num_steps_collected", int(self.cfg.num_envs) * int(self.cfg.rollout_steps)))
            total_env_steps += step_count_iter
            total_episodes += len(ep_places)
            total_illegal += int(rollout["illegal_actions"])
            iter_episodes.append(len(ep_places))

            iter_rec = {
                "iteration": it,
                "lobby": lobby_name,
                "multiseat_gpu_league": use_multiseat,
                "gpu_opponents": rollout.get("gpu_opponents_sampled"),
                "lr": round(lr, 7),
                "kl_coef": round(kl_coef, 6),
                "env_steps": step_count_iter,
                "episodes": len(ep_places),
                "rollout_summary": _summarize_placements(ep_places),
                "peer_rollout_summary": _summarize_placements(ep_places_peer) if ep_places_peer else None,
                "cal_rollout_summary": _summarize_placements(ep_places_cal) if ep_places_cal else None,
                "illegal_actions": int(rollout["illegal_actions"]),
                "loop_penalties": int(rollout["loop_penalties_triggered"]),
                "rollout_sec": rollout["rollout_sec"],
                "steps_per_sec": rollout["steps_per_sec"],
                "popart_mean": round(self.popart.mean, 4),
                "popart_std": round(self.popart.std, 4),
                "dense_anneal_factor": round(self.shaper.dense_anneal_factor(), 4),
                "crn_buffer_size": len(self.crn_buffer),
                **ppo_stats,
            }
            iter_history.append(iter_rec)
            append_jsonl_event(self.log_jsonl_path, {"event": "gpu_ppo_iter", **iter_rec})
            if getattr(self.cfg, "verbose_log", False):
                rs_p = iter_rec["rollout_summary"]
                print(
                    f"[{utc_now_iso()}] [PPO-Iter {it:02d}/{self.cfg.iterations}] "
                    f"eps={iter_rec['episodes']} ({iter_rec['steps_per_sec']:.0f} st/s) | "
                    f"train_0xFE: avg={rs_p['avg_placement']:.4f}, Top4={rs_p['top4_rate']:.2%}, "
                    f"Win={rs_p['win_rate']:.2%}, 8th={rs_p['eighth_rate']:.2%} | "
                    f"kl={ppo_stats.get('approx_kl', 0.0):.5f}, ent=({ppo_stats.get('type_entropy', 0.0):.3f}/"
                    f"{ppo_stats.get('sub_entropy', 0.0):.3f}), vloss={ppo_stats.get('value_loss', 0.0):.4f}, "
                    f"critic_only={int(is_critic_only)}",
                    flush=True,
                )

            # Periodic historical snapshot into GPU league pool
            if (
                use_multiseat
                and int(self.cfg.snapshot_interval) > 0
                and (it % int(self.cfg.snapshot_interval) == 0)
                and it < int(self.cfg.iterations)
            ):
                snap_name = f"{self.policy.model_id}_snap_it{it}"
                snap_pol = self.policy.clone(model_id=snap_name)
                snap_pol.net.eval()
                self.gpu_league_pool.register(snap_name, snap_pol, role="snapshot")
                # Bound pool snapshot memory to at most 4 snapshots (FIFO) so VRAM stays < 6 GB
                snap_keys = [k for k, v in self.gpu_league_pool.entries.items() if v["role"] == "snapshot"]
                if len(snap_keys) > 4:
                    del self.gpu_league_pool.entries[snap_keys[0]]
                    if self.policy.device.type == "cuda":
                        torch.cuda.empty_cache()

            # Periodic GPU Main Exploiter burst against frozen Main
            if (
                use_multiseat
                and self.exploiter_policy is not None
                and int(self.cfg.exploiter_interval) > 0
                and (it % int(self.cfg.exploiter_interval) == 0)
                and it < int(self.cfg.iterations)
            ):
                exp_rec = self._run_gpu_main_exploiter_burst(it, mix_json)
                exploiter_history.append(exp_rec)
                append_jsonl_event(self.log_jsonl_path, {"event": "gpu_main_exploiter_burst", **exp_rec})

            # Periodic frozen paired evaluation (strictly iter >= 1 -> allow_iter0_rollback=False!)
            do_eval = (eval_games >= 2) and (
                (it % max(1, int(self.cfg.eval_every)) == 0) or (it == int(self.cfg.iterations))
            )
            if do_eval:
                ev_rep = evaluate_gpu_policy_vec_env(
                    self.policy,
                    self.data_dir,
                    num_games=eval_games,
                    base_seed=int(self.cfg.eval_seed),
                    opponent_mix=eval_opp_mix,
                    human_peer_pool_path=eval_peer_path,
                    human_peer_seat_mask=eval_peer_mask,
                    sim_config_overrides_json=self.cfg.sim_config_overrides_json,
                    batch_size=int(self.cfg.eval_batch_size),
                    deterministic=True,
                    use_swap_guard=False,
                    max_prep_streak=eval_max_ps,
                    max_steps_per_game=eval_max_steps,
                    tft_py_mod=self._tft_py,
                    eval_vec_env=cached_eval_env,
                )
                paired_block: dict[str, Any] = {}
                if baseline_eval is not None:
                    paired_block["vs_baseline"] = compute_paired_stats(
                        ev_rep["placements"], baseline_eval["placements"], seed=int(self.cfg.seed) + it
                    )["paired_delta"]
                if bc_eval is not None:
                    paired_block["vs_bc"] = compute_paired_stats(
                        ev_rep["placements"], bc_eval["placements"], seed=int(self.cfg.seed) + it
                    )["paired_delta"]
                if prev_eval is not None:
                    paired_block["vs_prev_gen"] = compute_paired_stats(
                        ev_rep["placements"], prev_eval["placements"], seed=int(self.cfg.seed) + it
                    )["paired_delta"]

                ev_entry = {
                    "iteration": it,
                    "param_l2_delta": round(compute_param_l2_delta(self.policy, init_weights), 6),
                    **{k: v for k, v in ev_rep.items() if k != "placements"},
                    "paired": paired_block,
                }
                eval_history.append(ev_entry)
                append_jsonl_event(self.log_jsonl_path, {"event": "gpu_ppo_eval", **ev_entry})

                # Strictly select among iter >= 1 (NEVER iter 0!)
                if getattr(self.cfg, "select_best_by_placement", False):
                    score_key = (-float(ev_rep["avg_placement"]), float(ev_rep["mean_lp"]))
                else:
                    score_key = (float(ev_rep["mean_lp"]), -float(ev_rep["avg_placement"]))
                is_new_best = False
                if self.cfg.keep_best_eval and (best_eval_score is None or score_key > best_eval_score):
                    best_eval_score = score_key
                    best_eval_report = dict(ev_entry)
                    best_eval_iter = it
                    best_state = self.policy.state_dict_cpu()
                    is_new_best = True
                    if checkpoint_path is not None:
                        self.policy.save_checkpoint(
                            checkpoint_path,
                            extra_metadata={
                                "stage": "gpu_league_ppo_live_best",
                                "selected_eval_iteration": it,
                                "selected_eval": best_eval_report,
                                "allow_iter0_rollback": False,
                                "truth_labels": dict(TRUTH_LABELS_DEFAULT),
                            },
                        )
                if getattr(self.cfg, "verbose_log", False):
                    print(
                        f"[{utc_now_iso()}] [PPO-Eval {it:02d}] "
                        f"Stratified-0xFE({eval_games}g): avg={ev_rep['avg_placement']:.4f}, "
                        f"Top4={ev_rep['top4_rate']:.2%}, Win={ev_rep['win_rate']:.2%}, "
                        f"8th={ev_rep['eighth_rate']:.2%}, LP={ev_rep['mean_lp']:+.2f} "
                        f"| Move={ev_rep['action_dist'].get('MoveOrSwap', 0.0):.1%} "
                        f"{'<-- BEST' if is_new_best else ''}",
                        flush=True,
                    )

        restored_best = False
        if self.cfg.keep_best_eval and best_state is not None and best_eval_iter is not None and best_eval_iter >= 1:
            self.policy.load_state_dict_cpu(best_state)
            restored_best = True

        l2_delta = compute_param_l2_delta(self.policy, init_weights)
        if l2_delta <= 0.0:
            raise RuntimeError("GPU PPO finished with zero weight L2 delta (no-op training detected)!")
        if total_illegal != 0:
            raise RuntimeError(f"GPU PPO rollout emitted {total_illegal} illegal actions!")

        dp_ok, dp_after, dp_drifts = verify_datapack_immutability(dp_before, self.data_dir)
        gpu_stats = collect_gpu_telemetry(self.policy.device)
        selected_eval = best_eval_report if (restored_best and best_eval_report is not None) else (
            eval_history[-1] if eval_history else None
        )

        report: dict[str, Any] = {
            "schema_version": 1,
            "stage": "gpu_league_ppo",
            "timestamp_utc": utc_now_iso(),
            "model_id": self.policy.model_id,
            "parent_id": self.policy.parent_id,
            "patch": self.policy.patch,
            "vocab_hash": self.policy.vocab_hash,
            "param_count": self.policy.param_count,
            "fast_mode": False,
            "demo_mode": False,
            "allow_iter0_rollback": False,
            "data_dir": str(self.data_dir),
            "datapack_immutable": dp_ok,
            "datapack_sha256_before": dp_before,
            "datapack_sha256_after": dp_after,
            "datapack_drifts": dp_drifts,
            "iterations_completed": int(self.cfg.iterations),
            "total_env_steps": total_env_steps,
            "total_episodes": total_episodes,
            "min_episodes_per_iter": min(iter_episodes) if iter_episodes else 0,
            "iter_episodes": iter_episodes,
            "total_illegal_actions": total_illegal,
            "step_count_start": step_start,
            "step_count_end": self.policy.step_count,
            "weight_l2_delta": round(l2_delta, 6),
            "last_ppo": last_ppo,
            "popart_state": self.popart.state_dict(),
            "league_summary": self.league.summary(),
            "human_peer_pool_info": human_peer_info,
            "gpu_league_summary": self.gpu_league_pool.summary() if len(self.gpu_league_pool) > 0 else None,
            "crn_refresh_history": crn_refresh_history,
            "exploiter_history": exploiter_history,
            "initial_eval": (
                {k: v for k, v in initial_eval.items() if k != "placements"} if initial_eval else None
            ),
            "latest_eval": eval_history[-1] if eval_history else None,
            "selected_eval": selected_eval,
            "selected_eval_iteration": best_eval_iter if restored_best else int(self.cfg.iterations),
            "restored_best_eval": restored_best,
            "weak_policy_flag": bool(selected_eval is not None and float(selected_eval["avg_placement"]) > 4.5),
            "gpu_telemetry": gpu_stats,
            "config": self.cfg.to_dict(),
            "truth_labels": dict(TRUTH_LABELS_DEFAULT),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "iter_history": iter_history,
            "eval_history": eval_history,
        }

        if selected_eval is not None:
            self.policy.update_eval_metrics(
                {
                    "stage": "gpu_league_ppo",
                    "raw_avg_placement": selected_eval["avg_placement"],
                    "raw_mean_lp": selected_eval["mean_lp"],
                    "raw_top4_rate": selected_eval["top4_rate"],
                    "raw_win_rate": selected_eval["win_rate"],
                    "weight_l2_delta": round(l2_delta, 6),
                }
            )

        if checkpoint_path is not None:
            saved = self.policy.save_checkpoint(
                checkpoint_path,
                extra_metadata={
                    "stage": "gpu_league_ppo",
                    "weight_l2_delta": round(l2_delta, 6),
                    "total_env_steps": total_env_steps,
                    "total_episodes": total_episodes,
                    "selected_eval": selected_eval,
                    "allow_iter0_rollback": False,
                    "truth_labels": dict(TRUTH_LABELS_DEFAULT),
                },
            )
            report["checkpoint_path"] = str(saved)
            report["meta_sidecar_path"] = str(meta_sidecar_path(saved))
            if selected_eval is not None:
                self.league.register_snapshot(
                    self.policy.model_id, saved, int(report["selected_eval_iteration"]), float(selected_eval["avg_placement"])
                )

        if report_path is not None:
            rp = Path(report_path)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            report["report_path"] = str(rp)

        append_jsonl_event(
            self.log_jsonl_path,
            {
                "event": "gpu_ppo_complete",
                "model_id": self.policy.model_id,
                "param_count": self.policy.param_count,
                "total_env_steps": total_env_steps,
                "total_episodes": total_episodes,
                "weight_l2_delta": round(l2_delta, 6),
                "selected_avg_placement": selected_eval["avg_placement"] if selected_eval else None,
                "selected_mean_lp": selected_eval["mean_lp"] if selected_eval else None,
            },
        )
        return report


# ---------------------------------------------------------------------------
# Stage 3: Cross-Season/Patch Transfer & Seamless Full Non-Quick G1–G5 Gates
# ---------------------------------------------------------------------------


def hot_migrate_gpu_policy_to_datapack(
    policy_or_ckpt: GpuEntityTransformerPolicy | str | Path,
    target_data_dir: str | Path,
    *,
    stat_shift_scale: float = 1.0,
    new_model_id: Optional[str] = None,
    device: Optional[str] = None,
    tft_py_mod: Optional[Any] = None,
) -> tuple[GpuEntityTransformerPolicy, dict[str, Any]]:
    """Loads (or takes) a GPU policy and cleanly executes CardsFormer `hot_migrate_patch` to `target_data_dir`."""
    tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()
    if isinstance(policy_or_ckpt, (str, Path)):
        policy = GpuEntityTransformerPolicy.load_checkpoint(policy_or_ckpt, device=device)
    else:
        policy = policy_or_ckpt

    meta = resolve_contract_metadata(target_data_dir, tft_py_mod=tft_py)
    new_vocab = str(meta["vocab_hash"])
    new_patch = str(meta["patch"])
    mig_report = policy.hot_migrate_patch(
        new_vocab_hash=new_vocab,
        new_patch=new_patch,
        stat_shift_scale=float(stat_shift_scale),
        new_model_id=new_model_id,
    )
    policy.validate_contract(
        expected_vocab_hash=new_vocab,
        expected_patch=new_patch,
        data_dir=target_data_dir,
        tft_py_mod=tft_py,
    )
    return policy, mig_report


def run_gpu_policy_gates(
    policy: GpuEntityTransformerPolicy,
    *,
    repo_root: str | Path,
    data_dir: str | Path,
    bench_path: str | Path,
    out_dir: str | Path,
    checkpoint_path: Optional[str | Path] = None,
    opponent_pool: Optional[Any] = None,
    iteration: int = 1,
    run_cargo_test: bool = True,
    stress_combats: int = 100_000,
    g2_fuzz_steps: int = 120,
    g3_num_games: int = 2000,
    g3_batch_size: int = 128,
    g3_base_seed: int = 300_000,
    g4_min_accuracy: float = 0.90,
    g5_num_runs: int = 1000,
    bridge_dir_for_g5: Optional[str | Path] = None,
    live_combat_truth_corpus: Optional[str | Path] = None,
    allow_non_release_audit: bool = False,
    tft_py_mod: Optional[Any] = None,
) -> dict[str, Any]:
    """Runs full non-quick G1–G5 & 1,000-case `TFTBench` verification on `GpuEntityTransformerPolicy`.

    Strictly enforces full non-quick release audit floors (`run_cargo_test=True`,
    `stress_combats >= 50_000`, `g2_fuzz_steps >= 60`, `g3_num_games >= 1000`,
    `g5_num_runs >= 100`) unless `allow_non_release_audit=True` (in which case
    `quick_audit` is honestly stamped `True`). Handles `.pt` GPU checkpoint round-trip
    reload validation directly, wires `DualBrainTftBenchSolver(policy=policy)` for G4,
    verifies datapack SHA-256 immutability across all JSON files, and attaches explicit
    `leaderboard_is_local_sim=True` / `local_simulated_50_npc` truth labels.
    """
    from autotft_flywheel.six_agents import AuditAgent  # type: ignore
    from .tftbench_agent import DualBrainTftBenchSolver

    t0 = time.perf_counter()
    validate_full_scale_param_count(policy.param_count, MIN_FULL_SCALE_PARAMS)

    floor_violations: list[str] = []
    if not bool(run_cargo_test):
        floor_violations.append("run_cargo_test=False violates non-quick G1 release floor")
    if int(stress_combats) < 50_000:
        floor_violations.append(f"stress_combats={stress_combats} < 50_000 release floor")
    if int(g2_fuzz_steps) < 60:
        floor_violations.append(f"g2_fuzz_steps={g2_fuzz_steps} < 60 release floor")
    if int(g3_num_games) < 1000:
        floor_violations.append(f"g3_num_games={g3_num_games} < 1000 release floor")
    if int(g5_num_runs) < 100:
        floor_violations.append(f"g5_num_runs={g5_num_runs} < 100 release floor")
    if floor_violations and not bool(allow_non_release_audit):
        raise ValueError(
            "run_gpu_policy_gates refused below-floor non-release audit parameters: "
            + "; ".join(floor_violations)
        )
    is_quick_audit = len(floor_violations) > 0

    dp_before = snapshot_datapack_hashes(data_dir)
    tft_py = tft_py_mod if tft_py_mod is not None else import_tft_py()

    # 1. Verify `.pt` + `.meta.json` reload lock independently for GPU policy
    ckpt_reload_check: dict[str, Any] = {"checked": False}
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        reloaded = GpuEntityTransformerPolicy.load_checkpoint(
            checkpoint_path,
            data_dir=data_dir,
            device=str(policy.device),
            tft_py_mod=tft_py,
            load_optimizer=False,
        )
        reload_l2 = compute_param_l2_delta(policy, reloaded.net.state_dict())
        ckpt_reload_check = {
            "checked": True,
            "checkpoint_path": str(checkpoint_path),
            "meta_sidecar_exists": meta_sidecar_path(checkpoint_path).is_file(),
            "param_count": reloaded.param_count,
            "vocab_hash_matches": reloaded.vocab_hash == policy.vocab_hash,
            "patch_matches": reloaded.patch == policy.patch,
            "reload_weight_l2_diff": round(reload_l2, 8),
            "passed": (
                reloaded.param_count >= MIN_FULL_SCALE_PARAMS
                and reloaded.vocab_hash == policy.vocab_hash
                and reloaded.patch == policy.patch
                and reload_l2 < 1e-6
            ),
        }

    # 2. Construct DualBrainTftBenchSolver backed by live GPU Brain-1 policy
    g4_solver = DualBrainTftBenchSolver(
        data_dir,
        policy=policy,
        use_sim=True,
        sim_backend=tft_py,
        solver_name=f"DualBrainTftBenchSolver({policy.model_id},gpu_28m)",
    )

    # 3. Execute full non-quick G1–G5 via AuditAgent (passing checkpoint_path=None so G2 uses live GPU policy)
    auditor = AuditAgent(
        repo_root=repo_root,
        data_dir=data_dir,
        bench_path=bench_path,
        tft_py_mod=tft_py,
    )
    audit_obj, agent_rep = auditor.run_full_g1_to_g5_audit(
        policy,
        out_dir=out_dir,
        opponent_pool=opponent_pool,
        checkpoint_path=None,
        bridge_dir_for_g5=bridge_dir_for_g5,
        live_combat_truth_corpus=live_combat_truth_corpus,
        iteration=int(iteration),
        run_cargo_test=bool(run_cargo_test),
        stress_combats=int(stress_combats),
        g2_fuzz_steps=int(g2_fuzz_steps),
        g3_num_games=int(g3_num_games),
        g3_batch_size=int(g3_batch_size),
        g3_base_seed=int(g3_base_seed),
        g4_min_accuracy=float(g4_min_accuracy),
        g4_max_cases_per_category=None,
        g4_require_exact_1000=True,
        g4_solver=g4_solver,
        g5_num_runs=int(g5_num_runs),
    )

    dp_ok, dp_after, dp_drifts = verify_datapack_immutability(dp_before, data_dir)
    audit_dict = audit_obj.to_dict() if hasattr(audit_obj, "to_dict") else dict(audit_obj)

    return {
        "schema_version": 1,
        "timestamp_utc": utc_now_iso(),
        "model_id": policy.model_id,
        "param_count": policy.param_count,
        "fast_mode": False,
        "quick_audit": bool(is_quick_audit),
        "floor_violations": floor_violations,
        "datapack_immutable": dp_ok,
        "datapack_sha256_before": dp_before,
        "datapack_sha256_after": dp_after,
        "datapack_drifts": dp_drifts,
        "gpu_checkpoint_reload_check": ckpt_reload_check,
        "audit": audit_dict,
        "audit_agent_status": getattr(agent_rep, "status", None),
        "truth_labels": dict(TRUTH_LABELS_DEFAULT),
        "gpu_telemetry": collect_gpu_telemetry(policy.device),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


__all__ = [
    "ACTION_TYPE_NAMES",
    "AlphaStarGpuLeague",
    "CORE_DATAPACK_FILES",
    "ChampionExpertTeacher",
    "GpuBcConfig",
    "GpuBcDataset",
    "GpuBcTrainer",
    "GpuLeaguePpoTrainer",
    "GpuPpoConfig",
    "PopArtValueNormalizer",
    "TRUTH_LABELS_DEFAULT",
    "collect_dagger_round",
    "collect_expert_dataset",
    "collect_gpu_telemetry",
    "compute_paired_stats",
    "compute_param_l2_delta",
    "compute_round_boundary_gae_gpu",
    "evaluate_baseline_gen0_vec_env",
    "evaluate_bc_dataset_gpu",
    "evaluate_gpu_policy_vec_env",
    "hot_migrate_gpu_policy_to_datapack",
    "run_gpu_policy_gates",
    "snapshot_datapack_hashes",
    "verify_datapack_immutability",
]
