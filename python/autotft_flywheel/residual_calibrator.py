"""Leakage-Free Physics Calibrator & Physics-Guided Sim-to-Real Residual Models.

Implements both:
  Track A (Pure Physics Calibration — ZERO entity/board bias features):
    1. Stage-Aware Temperature Scaling (`TempScaledPhysics`)
    2. Latent-Variance Physical Margin Calibrator (`LatentVariancePhysics`) —
       models unobserved augment & micro-RNG variance to fix simulator
       overconfidence and drive G5 Winner CI >= 95%.

  Track B (Leakage-Free Physics-Guided Sim-to-Real Hybrid Models on PyTorch GPU/CPU):
    3. Antisymmetric Regularized Logistic Residual Model (`ResidualLinearLogit`)
    4. Antisymmetric Physics-Guided Residual MLP (`PhysicsGuidedResNetMLP`)
    5. Antisymmetric Cross-Team Unit Set-Transformer (`PhysicsGuidedSetTransformer`)
    6. Antisymmetric Neural Oblivious Decision Ensemble (`PhysicsGuidedNODE`)
    7. Match-UUID-Grouped 5-Fold OOF Stacked & Calibrated Ensemble

STRICT SCIENTIFIC INTEGRITY GUARANTEES:
  - Every feature extractor accepts ONLY `precombat_view` + `CombatSimResult` and
    runs `assert_no_forbidden_fields` on every input record.
  - ZERO post-combat fields (`battle_stats`, `round_outcome`, `hp_loss`, etc.) and
    ZERO MetaTFT `reference_baseline` / `winrate_info` fields ever enter features.
  - Strict Match-UUID-grouped K-fold CV on Train, model selection on Val, and
    100% reproducible checkpoint serialization for independent Holdout audit.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .macro_g5_eval import (
    CombatSimResult,
    DatapackAliasResolver,
    MacroCombatRecord,
    MacroSimRunner,
    SimUnitTelemetry,
    UnitPlacementInput,
    assert_disjoint_splits,
    assert_no_forbidden_fields,
    canonical_unit_key,
    compute_active_traits_from_units,
    compute_binary_classification_metrics,
    evaluate_predictions,
    load_benchmark_split,
    render_macro_g5_markdown,
)
from .position_ingest import DatapackContext, load_datapack_context
from .research_memory import utc_now_iso

# ---------------------------------------------------------------------------
# Constants & Feature Manifests
# ---------------------------------------------------------------------------

MAX_UNITS_PER_TEAM = 14
MAX_ITEMS_PER_UNIT = 3
ROLE_VOCAB: tuple[str, ...] = (
    "Unknown",
    "Tank",
    "Fighter",
    "Marksman",
    "Caster",
    "Assassin",
    "Specialist",
)
ROLE_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(ROLE_VOCAB)}

PHYSICS_FEATURE_NAMES: tuple[str, ...] = (
    "p_sim_diff",  # p_blue - p_red
    "logit_p_e2",  # logit(clip(p_blue, 1e-2))
    "logit_p_e3",  # logit(clip(p_blue, 1e-3))
    "logit_p_e4",  # logit(clip(p_blue, 1e-4))
    "surv_diff_mean",
    "surv_diff_p05",
    "surv_diff_p50",
    "surv_diff_p95",
    "surv_log_ratio",
    "hp_diff_mean_k",
    "hp_diff_p50_k",
    "hp_log_ratio",
    "hp_frac_diff",
    "sim_dmg_log_ratio",
    "sim_phy_log_ratio",
    "sim_mag_log_ratio",
    "sim_true_log_ratio",
    "sim_blocked_log_ratio",
    "sim_taken_log_ratio",
    "sim_shield_log_ratio",
    "sim_heal_log_ratio",
    "sim_casts_diff",
    "sim_kills_diff",
    "sim_unit_surv_rate_diff",
    "sim_carry_surv_rate_diff",
    "sim_first_cast_diff",
    "sim_dps_diff_k",
    "sim_mit_ratio_diff",
    "sim_sustain_frac_diff",
    "stage_x_logit_e2",
    "stage_x_surv_diff",
    "stage_x_hp_frac_diff",
    "noisy_probe_logit",
    "noisy_probe_surv_diff",
    "noisy2_probe_logit",
    "noisy2_probe_surv_diff",
    "noisy_margin_slope",
    # Symmetric context scalars (invariant under swap -> paired as [ctx] or modulated by sign)
    "ctx_sim_entropy",
    "ctx_draw_rate",
    "ctx_duration_mean",
    "ctx_duration_std",
    "ctx_overtime_flag",
    "ctx_surv_std_sum",
    "ctx_stage_norm",
    "ctx_round_norm",
    "ctx_mirror_disagreement",
)

# Indices inside PHYSICS_FEATURE_NAMES that flip sign under Blue <-> Red swap vs stay invariant
PHYSICS_ANTISYM_DIM = 37  # indices 0..36 negate on swap; 37..45 are symmetric context

BOARD_DIFF_FEATURE_NAMES: tuple[str, ...] = (
    "unit_count_diff",
    "gold_value_diff",
    "gold_value_log_ratio",
    "star_sum_diff",
    "star2_count_diff",
    "star3_count_diff",
    "cost4_count_diff",
    "cost5_count_diff",
    "max_cost_diff",
    "max_star_diff",
    "item_count_diff",
    "completed_item_diff",
    "component_item_diff",
    "radiant_item_diff",
    "artifact_item_diff",
    "emblem_item_diff",
    "max_unit_items_diff",
    "item_star_synergy_diff",
    "static_hp_log_ratio",
    "static_ehp_phy_log_ratio",
    "static_ehp_mag_log_ratio",
    "static_aa_dps_log_ratio",
    "static_armor_mean_diff",
    "static_mr_mean_diff",
    "static_range_mean_diff",
    "frontline_count_diff",
    "frontline_ratio_diff",
    "solo_frontline_diff",
    "back_corner_occ_diff",
    "clump_score_diff",
    "role_tank_diff",
    "role_fighter_diff",
    "role_marksman_diff",
    "role_caster_diff",
    "role_assassin_diff",
    "active_trait_count_diff",
    "max_trait_depth_diff",
    "total_trait_units_diff",
    "known_augment_count_diff",
    "carry_frontline_cover_diff",
    "solo_unit_early_diff",
    "unit_count_abs_gap_sign",
    # Symmetric matchup-level context (indices 42..47)
    "ctx_total_units",
    "ctx_total_items",
    "ctx_carry_same_side",
    "ctx_carry_col_dist",
    "ctx_has_collab",
    "ctx_has_known_augment",
)
BOARD_ANTISYM_DIM = 42  # indices 0..41 negate on swap; 42..47 stay invariant

UNIT_CONT_DIM = 30


def _logit(p: float, eps: float) -> float:
    pc = max(eps, min(1.0 - eps, float(p)))
    return math.log(pc / (1.0 - pc))


def _safe_log_ratio(a: float, b: float, smooth: float = 1.0) -> float:
    return math.log((max(0.0, float(a)) + smooth) / (max(0.0, float(b)) + smooth))


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Vocabulary Builder (Strictly fit on Train + Datapack!)
# ---------------------------------------------------------------------------


@dataclass
class EntityVocab:
    champ_to_idx: dict[str, int]  # 0 = PAD, 1 = UNK
    item_to_idx: dict[str, int]  # 0 = PAD, 1 = UNK
    trait_to_idx: dict[str, int]  # 0..T-1
    sparse_names: list[str]
    sparse_to_idx: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "champ_to_idx": self.champ_to_idx,
            "item_to_idx": self.item_to_idx,
            "trait_to_idx": self.trait_to_idx,
            "sparse_names": self.sparse_names,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EntityVocab":
        sp_names = list(d["sparse_names"])
        return cls(
            champ_to_idx={str(k): int(v) for k, v in d["champ_to_idx"].items()},
            item_to_idx={str(k): int(v) for k, v in d["item_to_idx"].items()},
            trait_to_idx={str(k): int(v) for k, v in d["trait_to_idx"].items()},
            sparse_names=sp_names,
            sparse_to_idx={n: i for i, n in enumerate(sp_names)},
        )


def build_entity_vocab(
    train_records: Sequence[MacroCombatRecord],
    dp: DatapackContext,
    alias_resolver: DatapackAliasResolver,
    *,
    min_sparse_count: int = 10,
) -> EntityVocab:
    """Builds entity ID vocabularies strictly from datapack + Train split."""
    champs = sorted(dp.champions_by_id.keys())
    items = sorted(dp.items_by_id.keys())
    traits = sorted(dp.trait_ids)

    champ_to_idx = {"<PAD>": 0, "<UNK>": 1}
    for c in champs:
        if c not in champ_to_idx:
            champ_to_idx[c] = len(champ_to_idx)

    item_to_idx = {"<PAD>": 0, "<UNK>": 1}
    for it in items:
        if it not in item_to_idx:
            item_to_idx[it] = len(item_to_idx)

    trait_to_idx = {t: i for i, t in enumerate(traits)}

    sparse_counts: Counter[str] = Counter()
    for rec in train_records:
        pre = rec.to_precombat_view()
        assert_no_forbidden_fields(pre, context="build_entity_vocab")
        for side_k in ("blue_units", "red_units"):
            units_in = rec.blue_units if side_k == "blue_units" else rec.red_units
            for u in units_in:
                cid = alias_resolver.resolve_champion(u.champion_id, u.raw_name) or u.raw_name
                sparse_counts[f"champ:{cid}"] += 1
                sparse_counts[f"champ_star:{cid}@{u.star}"] += 1
                for it in (u.mapped_items or u.raw_items):
                    mit = alias_resolver.resolve_item(it) or it
                    sparse_counts[f"item:{mit}"] += 1
            tr = compute_active_traits_from_units(units_in, dp, rec.collab_pieces, alias_resolver=alias_resolver)
            for tn, tc in tr.items():
                if tc >= 2:
                    sparse_counts[f"trait:{tn}"] += 1
                    sparse_counts[f"trait_ge:{tn}>={2 if tc < 4 else (4 if tc < 6 else 6)}"] += 1
        for aug in list(rec.blue_augments) + list(rec.red_augments):
            sparse_counts[f"aug:{aug}"] += 1

    sparse_names = sorted(k for k, v in sparse_counts.items() if v >= min_sparse_count)
    return EntityVocab(
        champ_to_idx=champ_to_idx,
        item_to_idx=item_to_idx,
        trait_to_idx=trait_to_idx,
        sparse_names=sparse_names,
        sparse_to_idx={n: i for i, n in enumerate(sparse_names)},
    )


# ---------------------------------------------------------------------------
# Strict Leakage-Free Feature Extraction
# ---------------------------------------------------------------------------


def _classify_item_kind(item_id: str, dp: DatapackContext) -> str:
    idef = dp.items_by_id.get(item_id, {})
    kind = str(idef.get("kind") or idef.get("category") or "").lower()
    il = item_id.lower()
    if "emblem" in il or "emblem" in kind or idef.get("grants_trait"):
        return "emblem"
    if "radiant" in il or "radiant" in kind:
        return "radiant"
    if "artifact" in il or "ornn" in il or "artifact" in kind:
        return "artifact"
    if "component" in il or kind == "component":
        return "component"
    return "completed"


def _unit_static_stats(
    cid: Optional[str],
    star: int,
    mapped_items: Sequence[str],
    dp: DatapackContext,
) -> dict[str, float]:
    cdef = dp.champions_by_id.get(cid or "", {})
    stats = cdef.get("stats", {}) if isinstance(cdef.get("stats"), Mapping) else {}
    cost = float(cdef.get("cost", 1) or 1)
    s_idx = max(0, min(2, int(star) - 1))

    def _star_val(v: Any, default: float) -> float:
        if isinstance(v, list) and v:
            return float(v[min(s_idx, len(v) - 1)])
        if isinstance(v, (int, float)):
            return float(v)
        return default

    hp = _star_val(stats.get("hp"), 650.0 * (1.8 ** s_idx))
    ad = _star_val(stats.get("ad"), 50.0 * (1.5 ** s_idx))
    as_val = float(stats.get("attack_speed", stats.get("as", 0.70)) or 0.70)
    armor = float(stats.get("armor", 30.0) or 30.0)
    mr = float(stats.get("mr", 30.0) or 30.0)
    rng = float(stats.get("range_hex", stats.get("range", 1.0)) or 1.0)
    max_mana = float(stats.get("max_mana", 80.0) or 80.0)
    start_mana = float(stats.get("start_mana", 0.0) or 0.0)
    ap = 100.0

    # Add flat static item stats when available in datapack
    for iid in mapped_items:
        idef = dp.items_by_id.get(iid, {})
        istats = idef.get("stats", {}) if isinstance(idef.get("stats"), Mapping) else {}
        hp += float(istats.get("hp", istats.get("HpFlat", 0.0)) or 0.0)
        armor += float(istats.get("armor", istats.get("Armor", 0.0)) or 0.0)
        mr += float(istats.get("mr", istats.get("Mr", 0.0)) or 0.0)
        ap += float(istats.get("ap", istats.get("ApFlat", 0.0)) or 0.0)
        ad_pct = float(istats.get("ad_pct", istats.get("AdPct", 0.0)) or 0.0)
        as_pct = float(istats.get("as_pct", istats.get("AsPct", 0.0)) or 0.0)
        ad *= 1.0 + ad_pct
        as_val *= 1.0 + as_pct

    role_s = str(cdef.get("role", "Unknown"))
    role_idx = ROLE_TO_IDX.get(role_s, 0)
    gold_val = cost * (3.0 ** max(0, int(star) - 1))
    ehp_phy = hp * (1.0 + max(0.0, armor) / 100.0)
    ehp_mag = hp * (1.0 + max(0.0, mr) / 100.0)
    return {
        "cost": cost,
        "gold_val": gold_val,
        "hp": hp,
        "ad": ad,
        "as": as_val,
        "armor": armor,
        "mr": mr,
        "ap": ap,
        "range": rng,
        "max_mana": max_mana,
        "start_mana": start_mana,
        "role_idx": float(role_idx),
        "ehp_phy": ehp_phy,
        "ehp_mag": ehp_mag,
        "aa_dps": ad * as_val,
    }


def _match_sim_telemetry_to_units(
    units: Sequence[Mapping[str, Any]],
    team_label: str,
    sim_result: CombatSimResult,
    alias_resolver: DatapackAliasResolver,
) -> list[Optional[SimUnitTelemetry]]:
    team_tel = [u for u in sim_result.unit_telemetry if u.team == team_label]
    used: set[int] = set()
    matched: list[Optional[SimUnitTelemetry]] = []
    for u in units:
        cid = alias_resolver.resolve_champion(u.get("champion_id"), u.get("raw_name")) or str(
            u.get("champion_id") or u.get("raw_name") or ""
        )
        r_u, c_u, s_u = int(u.get("row", 0)), int(u.get("col", 0)), int(u.get("star", 1))
        found: Optional[SimUnitTelemetry] = None
        # Pass 1: exact (cid, row, col, star)
        for i, t in enumerate(team_tel):
            if i in used:
                continue
            tcid = alias_resolver.resolve_champion(t.champion_id, t.champion_id) or t.champion_id
            if tcid == cid and t.row == r_u and t.col == c_u and t.star == s_u:
                used.add(i)
                found = t
                break
        # Pass 2: same champion_id
        if found is None:
            for i, t in enumerate(team_tel):
                if i in used:
                    continue
                tcid = alias_resolver.resolve_champion(t.champion_id, t.champion_id) or t.champion_id
                if tcid == cid:
                    used.add(i)
                    found = t
                    break
        matched.append(found)
    return matched


@dataclass
class EncodedDataset:
    combat_ids: list[str]
    match_uuids: list[str]
    stages: np.ndarray  # [N]
    y: np.ndarray  # [N] float32
    phys: np.ndarray  # [N, P] float32
    board: np.ndarray  # [N, B] float32
    sparse: np.ndarray  # [N, S] float32
    # Unit token tensors for Cross-Team Set-Transformer:
    # Blue slots 0..M-1, Red slots M..2M-1
    unit_champ_ids: np.ndarray  # [N, 2M] int64
    unit_item_ids: np.ndarray  # [N, 2M, 3] int64
    unit_role_ids: np.ndarray  # [N, 2M] int64
    unit_team_sign: np.ndarray  # [N, 2M] float32 (+1 blue, -1 red)
    unit_mask: np.ndarray  # [N, 2M] bool (True = valid unit)
    unit_cont: np.ndarray  # [N, 2M, U] float32
    blue_trait_vec: np.ndarray  # [N, T] float32
    red_trait_vec: np.ndarray  # [N, T] float32


def encode_records_leakage_free(
    records: Sequence[MacroCombatRecord],
    sim_results: Mapping[str, CombatSimResult],
    dp: DatapackContext,
    alias_resolver: DatapackAliasResolver,
    vocab: EntityVocab,
) -> EncodedDataset:
    """Builds all numerical & token tensors strictly from `to_precombat_view()` + `CombatSimResult`."""
    valid_items: list[tuple[MacroCombatRecord, dict[str, Any], CombatSimResult]] = []
    for rec in records:
        gt = rec.ground_truth_only
        sr = sim_results.get(rec.combat_id)
        if gt.y_blue is None or sr is None or sr.status != "ok":
            continue
        pre = rec.to_precombat_view()
        assert_no_forbidden_fields(pre, context=f"encode_records:{rec.combat_id}")
        valid_items.append((rec, pre, sr))

    n = len(valid_items)
    m = MAX_UNITS_PER_TEAM
    n_phys = len(PHYSICS_FEATURE_NAMES)
    n_board = len(BOARD_DIFF_FEATURE_NAMES)
    n_sparse = len(vocab.sparse_names)
    n_traits = max(1, len(vocab.trait_to_idx))

    combat_ids: list[str] = []
    match_uuids: list[str] = []
    stages = np.zeros(n, dtype=np.int32)
    y_arr = np.zeros(n, dtype=np.float32)
    phys = np.zeros((n, n_phys), dtype=np.float32)
    board = np.zeros((n, n_board), dtype=np.float32)
    sparse = np.zeros((n, n_sparse), dtype=np.float32)

    u_champ = np.zeros((n, 2 * m), dtype=np.int64)
    u_items = np.zeros((n, 2 * m, MAX_ITEMS_PER_UNIT), dtype=np.int64)
    u_role = np.zeros((n, 2 * m), dtype=np.int64)
    u_team = np.zeros((n, 2 * m), dtype=np.float32)
    u_mask = np.zeros((n, 2 * m), dtype=bool)
    u_cont = np.zeros((n, 2 * m, UNIT_CONT_DIM), dtype=np.float32)
    b_tr_vec = np.zeros((n, n_traits), dtype=np.float32)
    r_tr_vec = np.zeros((n, n_traits), dtype=np.float32)

    for idx, (rec, pre, sr) in enumerate(valid_items):
        combat_ids.append(rec.combat_id)
        match_uuids.append(rec.group_id)
        st = max(1, min(7, int(pre["stage"] or 4)))
        rn = max(1, min(7, int(pre["round_num"] or 1)))
        stages[idx] = st
        y_arr[idx] = float(rec.ground_truth_only.y_blue)  # type: ignore[arg-type]

        def _summarize_team(
            raw_units: Sequence[Mapping[str, Any]],
            team_label: str,
            unit_objs: Sequence[UnitPlacementInput],
            augs: Sequence[str],
            slot_offset: int,
            sign: float,
            trait_vec_row: np.ndarray,
        ) -> dict[str, float]:
            matched_tel = _match_sim_telemetry_to_units(raw_units, team_label, sr, alias_resolver)
            u_cnt = len(raw_units)
            gold_sum = 0.0
            star_sum = 0.0
            star2 = star3 = cost4 = cost5 = 0.0
            max_cost = max_star = 0.0
            it_cnt = comp_it = comp_raw = rad_it = art_it = emb_it = max_u_it = 0.0
            it_star_syn = 0.0
            tot_hp = tot_ehp_p = tot_ehp_m = tot_dps = 0.0
            arm_sum = mr_sum = rng_sum = 0.0
            front_cnt = front_r0 = back_corner = 0.0
            roles_c = Counter()
            carry_col = 3.0
            carry_score = -1.0
            carry_front_cover = 0.0
            coords: list[tuple[int, int]] = []

            # Sim telemetry aggregates
            s_tot = s_phy = s_mag = s_tru = s_blk = s_tkn = s_shd = s_hl = 0.0
            s_casts = s_kills = 0.0
            s_surv_vals: list[float] = []
            s_fc_vals: list[float] = []
            best_sim_dmg = -1.0
            carry_sim_surv = 0.5

            for j, (u_d, tel) in enumerate(zip(raw_units[:m], matched_tel[:m])):
                cid = alias_resolver.resolve_champion(u_d.get("champion_id"), u_d.get("raw_name"))
                raw_its = list(u_d.get("raw_items") or u_d.get("mapped_items") or [])
                m_its: list[str] = []
                for rit in raw_its[:MAX_ITEMS_PER_UNIT]:
                    mit = alias_resolver.resolve_item(str(rit))
                    if mit:
                        m_its.append(mit)

                star = max(1, min(4, int(u_d.get("star", 1))))
                row = int(u_d.get("row", 0))
                col = int(u_d.get("col", 3))
                coords.append((row, col))
                st_info = _unit_static_stats(cid, star, m_its, dp)

                gold_sum += st_info["gold_val"]
                star_sum += float(star)
                if star == 2:
                    star2 += 1.0
                elif star >= 3:
                    star3 += 1.0
                if st_info["cost"] == 4:
                    cost4 += 1.0
                elif st_info["cost"] >= 5:
                    cost5 += 1.0
                max_cost = max(max_cost, st_info["cost"])
                max_star = max(max_star, float(star))

                n_it = len(raw_its)
                it_cnt += float(n_it)
                max_u_it = max(max_u_it, float(n_it))
                it_star_syn += float(n_it) * float(star) * st_info["cost"]
                for mit in m_its:
                    ik = _classify_item_kind(mit, dp)
                    if ik == "completed":
                        comp_it += 1.0
                    elif ik == "component":
                        comp_raw += 1.0
                    elif ik == "radiant":
                        rad_it += 1.0
                    elif ik == "artifact":
                        art_it += 1.0
                    elif ik == "emblem":
                        emb_it += 1.0

                tot_hp += st_info["hp"]
                tot_ehp_p += st_info["ehp_phy"]
                tot_ehp_m += st_info["ehp_mag"]
                tot_dps += st_info["aa_dps"]
                arm_sum += st_info["armor"]
                mr_sum += st_info["mr"]
                rng_sum += st_info["range"]
                if row <= 1:
                    front_cnt += 1.0
                if row == 0:
                    front_r0 += 1.0
                if row == 3 and col in (0, 1, 5, 6):
                    back_corner += 1.0
                r_idx = int(st_info["role_idx"])
                roles_c[r_idx] += 1

                c_sc = float(n_it) * 10.0 + st_info["cost"] * float(star)
                if c_sc > carry_score:
                    carry_score = c_sc
                    carry_col = float(col)

                # Sparse entity counts
                if cid:
                    for key in (f"champ:{cid}", f"champ_star:{cid}@{star}"):
                        si = vocab.sparse_to_idx.get(key)
                        if si is not None:
                            sparse[idx, si] += sign
                for mit in m_its:
                    si = vocab.sparse_to_idx.get(f"item:{mit}")
                    if si is not None:
                        sparse[idx, si] += sign

                # Per-unit simulated telemetry
                t_tot = t_phy = t_mag = t_tru = t_blk = t_tkn = t_shd = t_hl = 0.0
                t_casts = t_kills = 0.0
                t_surv = 0.5
                t_crate = 0.0
                t_fc = 0.0
                if tel is not None:
                    t_tot = float(tel.total_dmg_mean or 0.0)
                    t_phy = float(tel.phy_dmg_mean or 0.0)
                    t_mag = float(tel.mag_dmg_mean or 0.0)
                    t_tru = float(tel.true_dmg_mean or 0.0)
                    t_blk = float(tel.damage_blocked_mean or 0.0)
                    t_tkn = float(tel.damage_taken_mean or 0.0)
                    t_shd = float(tel.shielding_done_mean or 0.0)
                    t_hl = float(tel.healing_done_mean or 0.0)
                    t_casts = float(tel.casts_mean or 0.0)
                    t_kills = float(tel.kills_mean or 0.0)
                    t_crate = float(tel.cast_rate or 0.0)
                    if tel.survival_rate is not None:
                        t_surv = float(tel.survival_rate)
                        s_surv_vals.append(t_surv)
                    if tel.first_cast_mean_sec is not None:
                        t_fc = float(tel.first_cast_mean_sec)
                        s_fc_vals.append(t_fc)
                    if t_tot > best_sim_dmg:
                        best_sim_dmg = t_tot
                        carry_sim_surv = t_surv

                s_tot += t_tot
                s_phy += t_phy
                s_mag += t_mag
                s_tru += t_tru
                s_blk += t_blk
                s_tkn += t_tkn
                s_shd += t_shd
                s_hl += t_hl
                s_casts += t_casts
                s_kills += t_kills

                # Fill Set-Transformer unit token
                slot = slot_offset + j
                u_mask[idx, slot] = True
                u_team[idx, slot] = sign
                u_champ[idx, slot] = vocab.champ_to_idx.get(cid or "", 1)
                u_role[idx, slot] = r_idx
                for k_i, mit in enumerate(m_its[:MAX_ITEMS_PER_UNIT]):
                    u_items[idx, slot, k_i] = vocab.item_to_idx.get(mit, 1)

                t_denom = max(1.0, t_tot)
                u_cont[idx, slot] = np.array(
                    [
                        (star - 1.0) / 2.0,
                        st_info["cost"] / 5.0,
                        math.log1p(st_info["gold_val"]) / 4.0,
                        row / 3.0,
                        (col - 3.0) / 3.0,
                        1.0 if row <= 1 else 0.0,
                        1.0 if (row == 3 and col in (0, 6)) else 0.0,
                        n_it / 3.0,
                        math.log1p(st_info["hp"]) / 8.0,
                        math.log1p(st_info["ad"]) / 6.0,
                        st_info["as"] / 2.0,
                        st_info["armor"] / 100.0,
                        st_info["mr"] / 100.0,
                        st_info["range"] / 5.0,
                        st_info["max_mana"] / 120.0,
                        st_info["start_mana"] / 120.0,
                        # Per-unit Rust physics telemetry (purely simulated!)
                        math.log1p(max(0.0, t_tot)) / 9.0,
                        t_phy / t_denom,
                        t_mag / t_denom,
                        t_tru / t_denom,
                        math.log1p(max(0.0, t_blk)) / 9.0,
                        math.log1p(max(0.0, t_tkn)) / 9.0,
                        math.log1p(max(0.0, t_shd)) / 8.0,
                        math.log1p(max(0.0, t_hl)) / 8.0,
                        t_surv,
                        t_crate,
                        min(20.0, t_fc) / 20.0,
                        min(10.0, t_casts) / 5.0 + 0.1 * t_kills,
                        t_tot,  # overwritten below with team dmg share
                        t_tkn,  # overwritten below with team taken share
                    ],
                    dtype=np.float32,
                )

            # Normalize per-unit team damage & damage-taken shares (identifies carry & tank!)
            team_dmg_norm = max(1.0, s_tot)
            team_tkn_norm = max(1.0, s_tkn)
            for j in range(min(m, len(raw_units))):
                u_cont[idx, slot_offset + j, 28] /= team_dmg_norm
                u_cont[idx, slot_offset + j, 29] /= team_tkn_norm

            # Clump score & frontline cover of main carry
            if len(coords) >= 2:
                dists = [
                    (abs(coords[a][0] - coords[b][0]) + abs(coords[a][1] - coords[b][1])) / 9.0
                    for a in range(len(coords))
                    for b in range(a + 1, len(coords))
                ]
                clump = max(0.0, min(1.0, 1.0 - float(np.mean(dists))))
            else:
                clump = 1.0
            for r_c, c_c in coords:
                if r_c <= 1 and abs(float(c_c) - carry_col) <= 1.5:
                    carry_front_cover += 1.0

            # Active traits
            tr_counts = compute_active_traits_from_units(
                unit_objs, dp, rec.collab_pieces, alias_resolver=alias_resolver
            )
            active_tr = 0.0
            max_tr_d = 0.0
            tot_tr_u = 0.0
            for tn, tc in tr_counts.items():
                ti = vocab.trait_to_idx.get(tn)
                if ti is not None:
                    trait_vec_row[ti] = min(1.0, tc / 6.0)
                if tc >= 2:
                    active_tr += 1.0
                    max_tr_d = max(max_tr_d, float(tc))
                    tot_tr_u += float(tc)
                    for key in (
                        f"trait:{tn}",
                        f"trait_ge:{tn}>={2 if tc < 4 else (4 if tc < 6 else 6)}",
                    ):
                        si = vocab.sparse_to_idx.get(key)
                        if si is not None:
                            sparse[idx, si] += sign
            for aug in augs:
                si = vocab.sparse_to_idx.get(f"aug:{aug}")
                if si is not None:
                    sparse[idx, si] += sign

            return {
                "u_cnt": float(u_cnt),
                "gold_sum": gold_sum,
                "star_sum": star_sum,
                "star2": star2,
                "star3": star3,
                "cost4": cost4,
                "cost5": cost5,
                "max_cost": max_cost,
                "max_star": max_star,
                "it_cnt": it_cnt,
                "comp_it": comp_it,
                "comp_raw": comp_raw,
                "rad_it": rad_it,
                "art_it": art_it,
                "emb_it": emb_it,
                "max_u_it": max_u_it,
                "it_star_syn": it_star_syn,
                "tot_hp": tot_hp,
                "tot_ehp_p": tot_ehp_p,
                "tot_ehp_m": tot_ehp_m,
                "tot_dps": tot_dps,
                "arm_mean": arm_sum / max(1, u_cnt),
                "mr_mean": mr_sum / max(1, u_cnt),
                "rng_mean": rng_sum / max(1, u_cnt),
                "front_cnt": front_cnt,
                "front_ratio": front_cnt / max(1, u_cnt),
                "solo_front": 1.0 if (front_r0 == 1.0 and u_cnt >= 3) else 0.0,
                "back_corner": back_corner / max(1, u_cnt),
                "clump": clump,
                "role_tank": float(roles_c[ROLE_TO_IDX["Tank"]]),
                "role_fighter": float(roles_c[ROLE_TO_IDX["Fighter"]]),
                "role_marksman": float(roles_c[ROLE_TO_IDX["Marksman"]]),
                "role_caster": float(roles_c[ROLE_TO_IDX["Caster"]]),
                "role_assassin": float(roles_c[ROLE_TO_IDX["Assassin"]]),
                "active_tr": active_tr,
                "max_tr_d": max_tr_d,
                "tot_tr_u": tot_tr_u,
                "known_aug": float(len(augs)),
                "carry_col": carry_col,
                "carry_front_cover": carry_front_cover,
                "s_tot": s_tot,
                "s_phy": s_phy,
                "s_mag": s_mag,
                "s_tru": s_tru,
                "s_blk": s_blk,
                "s_tkn": s_tkn,
                "s_shd": s_shd,
                "s_hl": s_hl,
                "s_casts": s_casts,
                "s_kills": s_kills,
                "s_surv_mean": float(np.mean(s_surv_vals)) if s_surv_vals else 0.5,
                "s_carry_surv": carry_sim_surv,
                "s_fc_mean": float(np.mean(s_fc_vals)) if s_fc_vals else 0.0,
            }

        bt = _summarize_team(
            pre["blue_units"], "Blue", rec.blue_units, rec.blue_augments, 0, +1.0, b_tr_vec[idx]
        )
        rt = _summarize_team(
            pre["red_units"], "Red", rec.red_units, rec.red_augments, m, -1.0, r_tr_vec[idx]
        )

        # ---- Fill PHYSICS_FEATURE_NAMES ----
        p_b = float(sr.blue_win_rate)
        p_r = float(sr.red_win_rate)
        p_d = float(sr.draw_rate)
        le2 = _logit(p_b, 1e-2)
        le3 = _logit(p_b, 1e-3)
        le4 = _logit(p_b, 1e-4)

        bs_m = float(sr.blue_survivors.get("mean", 0.0))
        rs_m = float(sr.red_survivors.get("mean", 0.0))
        bs_p05 = float(sr.blue_survivors.get("p05", 0.0))
        rs_p05 = float(sr.red_survivors.get("p05", 0.0))
        bs_p50 = float(sr.blue_survivors.get("p50", 0.0))
        rs_p50 = float(sr.red_survivors.get("p50", 0.0))
        bs_p95 = float(sr.blue_survivors.get("p95", 0.0))
        rs_p95 = float(sr.red_survivors.get("p95", 0.0))
        bs_std = float(sr.blue_survivors.get("std", 0.0))
        rs_std = float(sr.red_survivors.get("std", 0.0))

        bh_m = float(sr.blue_remaining_hp.get("mean", 0.0))
        rh_m = float(sr.red_remaining_hp.get("mean", 0.0))
        bh_p50 = float(sr.blue_remaining_hp.get("p50", 0.0))
        rh_p50 = float(sr.red_remaining_hp.get("p50", 0.0))
        hp_frac_diff = bh_m / max(100.0, bt["tot_hp"]) - rh_m / max(100.0, rt["tot_hp"])

        dur_m = float(sr.duration.get("mean", 15.0))
        dur_std = float(sr.duration.get("std", 0.0))
        dur_p95 = float(sr.duration.get("p95", dur_m))
        p_clip_ent = max(1e-6, min(1.0 - 1e-6, p_b))
        sim_ent = -(
            p_clip_ent * math.log(p_clip_ent) + (1.0 - p_clip_ent) * math.log(1.0 - p_clip_ent)
        )
        st_norm = (float(st) - 3.0) / 2.0
        rn_norm = (float(rn) - 3.5) / 3.0

        b_mit = bt["s_blk"] / (bt["s_tkn"] + bt["s_blk"] + 100.0)
        r_mit = rt["s_blk"] / (rt["s_tkn"] + rt["s_blk"] + 100.0)
        b_sus = (bt["s_shd"] + bt["s_hl"]) / max(100.0, bt["tot_hp"])
        r_sus = (rt["s_shd"] + rt["s_hl"]) / max(100.0, rt["tot_hp"])

        noisy_p = float(sr.extra_probes.get("noisy_p_blue", p_b))
        noisy_lg = _logit(noisy_p, 1e-2)
        noisy_sd = float(sr.extra_probes.get("noisy_surv_diff", bs_m - rs_m))
        noisy2_p = float(sr.extra_probes.get("noisy2_p_blue", noisy_p))
        noisy2_lg = _logit(noisy2_p, 1e-2)
        noisy2_sd = float(sr.extra_probes.get("noisy2_surv_diff", noisy_sd))
        mirr_dis = float(sr.extra_probes.get("mirror_disagreement", 0.0))

        phys[idx] = np.array(
            [
                p_b - p_r,
                le2,
                le3,
                le4,
                bs_m - rs_m,
                bs_p05 - rs_p95,
                bs_p50 - rs_p50,
                bs_p95 - rs_p05,
                _safe_log_ratio(bs_m, rs_m, 0.5),
                (bh_m - rh_m) / 1000.0,
                (bh_p50 - rh_p50) / 1000.0,
                _safe_log_ratio(bh_m, rh_m, 250.0),
                hp_frac_diff,
                _safe_log_ratio(bt["s_tot"], rt["s_tot"], 200.0),
                _safe_log_ratio(bt["s_phy"], rt["s_phy"], 100.0),
                _safe_log_ratio(bt["s_mag"], rt["s_mag"], 100.0),
                _safe_log_ratio(bt["s_tru"], rt["s_tru"], 50.0),
                _safe_log_ratio(bt["s_blk"], rt["s_blk"], 100.0),
                _safe_log_ratio(bt["s_tkn"], rt["s_tkn"], 200.0),
                _safe_log_ratio(bt["s_shd"], rt["s_shd"], 100.0),
                _safe_log_ratio(bt["s_hl"], rt["s_hl"], 100.0),
                bt["s_casts"] - rt["s_casts"],
                bt["s_kills"] - rt["s_kills"],
                bt["s_surv_mean"] - rt["s_surv_mean"],
                bt["s_carry_surv"] - rt["s_carry_surv"],
                bt["s_fc_mean"] - rt["s_fc_mean"],
                ((bt["s_tot"] - rt["s_tot"]) / max(1.0, dur_m)) / 1000.0,
                b_mit - r_mit,
                b_sus - r_sus,
                st_norm * le2,
                st_norm * (bs_m - rs_m),
                st_norm * hp_frac_diff,
                noisy_lg,
                noisy_sd,
                noisy2_lg,
                noisy2_sd,
                noisy_lg - noisy2_lg,
                # Symmetric context (indices 37..45)
                sim_ent,
                p_d,
                dur_m / 30.0,
                dur_std / 10.0,
                1.0 if dur_p95 >= 30.0 else 0.0,
                bs_std + rs_std,
                st_norm,
                rn_norm,
                mirr_dis,
            ],
            dtype=np.float32,
        )

        # ---- Fill BOARD_DIFF_FEATURE_NAMES ----
        # Red is mirrored onto global col = 6 - red_local_col
        carry_col_dist = abs(bt["carry_col"] - (6.0 - rt["carry_col"]))
        carry_same_side = 1.0 if carry_col_dist <= 2.0 else 0.0

        board[idx] = np.array(
            [
                bt["u_cnt"] - rt["u_cnt"],
                (bt["gold_sum"] - rt["gold_sum"]) / 10.0,
                _safe_log_ratio(bt["gold_sum"], rt["gold_sum"], 3.0),
                bt["star_sum"] - rt["star_sum"],
                bt["star2"] - rt["star2"],
                bt["star3"] - rt["star3"],
                bt["cost4"] - rt["cost4"],
                bt["cost5"] - rt["cost5"],
                bt["max_cost"] - rt["max_cost"],
                bt["max_star"] - rt["max_star"],
                bt["it_cnt"] - rt["it_cnt"],
                bt["comp_it"] - rt["comp_it"],
                bt["comp_raw"] - rt["comp_raw"],
                bt["rad_it"] - rt["rad_it"],
                bt["art_it"] - rt["art_it"],
                bt["emb_it"] - rt["emb_it"],
                bt["max_u_it"] - rt["max_u_it"],
                (bt["it_star_syn"] - rt["it_star_syn"]) / 20.0,
                _safe_log_ratio(bt["tot_hp"], rt["tot_hp"], 300.0),
                _safe_log_ratio(bt["tot_ehp_p"], rt["tot_ehp_p"], 400.0),
                _safe_log_ratio(bt["tot_ehp_m"], rt["tot_ehp_m"], 400.0),
                _safe_log_ratio(bt["tot_dps"], rt["tot_dps"], 50.0),
                (bt["arm_mean"] - rt["arm_mean"]) / 50.0,
                (bt["mr_mean"] - rt["mr_mean"]) / 50.0,
                bt["rng_mean"] - rt["rng_mean"],
                bt["front_cnt"] - rt["front_cnt"],
                bt["front_ratio"] - rt["front_ratio"],
                bt["solo_front"] - rt["solo_front"],
                bt["back_corner"] - rt["back_corner"],
                bt["clump"] - rt["clump"],
                bt["role_tank"] - rt["role_tank"],
                bt["role_fighter"] - rt["role_fighter"],
                bt["role_marksman"] - rt["role_marksman"],
                bt["role_caster"] - rt["role_caster"],
                bt["role_assassin"] - rt["role_assassin"],
                bt["active_tr"] - rt["active_tr"],
                bt["max_tr_d"] - rt["max_tr_d"],
                bt["tot_tr_u"] - rt["tot_tr_u"],
                bt["known_aug"] - rt["known_aug"],
                bt["carry_front_cover"] - rt["carry_front_cover"],
                (1.0 if (bt["u_cnt"] == 1.0 and st <= 3) else 0.0)
                - (1.0 if (rt["u_cnt"] == 1.0 and st <= 3) else 0.0),
                math.copysign(math.log1p(abs(bt["u_cnt"] - rt["u_cnt"])), bt["u_cnt"] - rt["u_cnt"]),
                # Symmetric context (indices 42..47)
                (bt["u_cnt"] + rt["u_cnt"]) / 16.0,
                (bt["it_cnt"] + rt["it_cnt"]) / 18.0,
                carry_same_side,
                carry_col_dist / 6.0,
                1.0 if rec.collab_pieces else 0.0,
                1.0 if rec.has_known_augment else 0.0,
            ],
            dtype=np.float32,
        )

    return EncodedDataset(
        combat_ids=combat_ids,
        match_uuids=match_uuids,
        stages=stages,
        y=y_arr,
        phys=phys,
        board=board,
        sparse=sparse,
        unit_champ_ids=u_champ,
        unit_item_ids=u_items,
        unit_role_ids=u_role,
        unit_team_sign=u_team,
        unit_mask=u_mask,
        unit_cont=u_cont,
        blue_trait_vec=b_tr_vec,
        red_trait_vec=r_tr_vec,
    )


def _swap_physics_tensor(phys: torch.Tensor) -> torch.Tensor:
    out = phys.clone()
    out[..., :PHYSICS_ANTISYM_DIM] = -out[..., :PHYSICS_ANTISYM_DIM]
    return out


def _swap_board_tensor(board: torch.Tensor) -> torch.Tensor:
    out = board.clone()
    out[..., :BOARD_ANTISYM_DIM] = -out[..., :BOARD_ANTISYM_DIM]
    return out


def _swap_unit_tensors(
    u_champ: torch.Tensor,
    u_items: torch.Tensor,
    u_role: torch.Tensor,
    u_team: torch.Tensor,
    u_mask: torch.Tensor,
    u_cont: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    m = MAX_UNITS_PER_TEAM
    return (
        torch.cat([u_champ[:, m:], u_champ[:, :m]], dim=1),
        torch.cat([u_items[:, m:], u_items[:, :m]], dim=1),
        torch.cat([u_role[:, m:], u_role[:, :m]], dim=1),
        torch.cat([-u_team[:, m:], -u_team[:, :m]], dim=1),
        torch.cat([u_mask[:, m:], u_mask[:, :m]], dim=1),
        torch.cat([u_cont[:, m:], u_cont[:, :m]], dim=1),
    )


# ---------------------------------------------------------------------------
# Match-UUID-Grouped K-Fold Splitter
# ---------------------------------------------------------------------------


def make_uuid_group_folds(match_uuids: Sequence[str], n_folds: int = 5, seed: int = 20260) -> np.ndarray:
    """Assigns each sample to a fold in `0..n_folds-1` with ZERO match-UUID overlap across folds."""
    unique_uuids = sorted(set(match_uuids))
    rng = random.Random(seed)
    rng.shuffle(unique_uuids)
    uuid_to_fold = {u: i % n_folds for i, u in enumerate(unique_uuids)}
    return np.array([uuid_to_fold[u] for u in match_uuids], dtype=np.int32)


# ---------------------------------------------------------------------------
# Track A: Pure Physics Calibrators (Zero Board/Entity Features!)
# ---------------------------------------------------------------------------


class PurePhysicsLatentCalibrator(nn.Module):
    """Calibrates pure Rust simulator physics outputs via stage-aware latent combat variance.

    Computes:
        logit = (w_antisym . x_phys_antisym) / softplus(sigma_0 + sigma_ctx . x_phys_ctx)
    Strictly antisymmetric under Blue <-> Red swap (`logit(R, B) = -logit(B, R)`).
    Uses ONLY Rust simulator outputs + stage/round (ZERO entity/board features!).
    """

    def __init__(self, phys_dim: int = len(PHYSICS_FEATURE_NAMES)) -> None:
        super().__init__()
        self.antisym_dim = PHYSICS_ANTISYM_DIM
        self.ctx_dim = phys_dim - PHYSICS_ANTISYM_DIM
        self.w_signal = nn.Linear(self.antisym_dim, 1, bias=False)
        self.w_temp = nn.Linear(self.ctx_dim, 1, bias=True)
        # Initialize close to temperature-scaled logit_p_e2
        nn.init.zeros_(self.w_signal.weight)
        with torch.no_grad():
            self.w_signal.weight[0, 1] = 0.65  # logit_p_e2
            self.w_signal.weight[0, 4] = 0.35  # surv_diff_mean
            self.w_signal.weight[0, 12] = 0.50  # hp_frac_diff
            nn.init.zeros_(self.w_temp.weight)
            self.w_temp.bias.fill_(0.55)  # softplus(0.55) ~ 1.0

    def forward(self, phys: torch.Tensor) -> torch.Tensor:
        sig = self.w_signal(phys[:, : self.antisym_dim]).squeeze(-1)
        temp = F.softplus(self.w_temp(phys[:, self.antisym_dim :]).squeeze(-1)) + 0.25
        return sig / temp


# ---------------------------------------------------------------------------
# Track B: Leakage-Free Antisymmetric Physics-Guided Neural & Tree Models
# ---------------------------------------------------------------------------


class AntisymLinearResidual(nn.Module):
    """L2-regularized antisymmetric logistic residual model over Physics + Board + Sparse Entities."""

    def __init__(self, phys_dim: int, board_dim: int, sparse_dim: int) -> None:
        super().__init__()
        self.in_dim = PHYSICS_ANTISYM_DIM + BOARD_ANTISYM_DIM + sparse_dim
        self.linear = nn.Linear(self.in_dim, 1, bias=False)
        self.temp_net = nn.Linear(
            (phys_dim - PHYSICS_ANTISYM_DIM) + (board_dim - BOARD_ANTISYM_DIM), 1, bias=True
        )
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.temp_net.weight)
        self.temp_net.bias.data.fill_(0.55)

    def forward(
        self, phys: torch.Tensor, board: torch.Tensor, sparse: torch.Tensor
    ) -> torch.Tensor:
        x_anti = torch.cat(
            [phys[:, :PHYSICS_ANTISYM_DIM], board[:, :BOARD_ANTISYM_DIM], sparse], dim=-1
        )
        x_ctx = torch.cat(
            [phys[:, PHYSICS_ANTISYM_DIM:], board[:, BOARD_ANTISYM_DIM:]], dim=-1
        )
        temp = F.softplus(self.temp_net(x_ctx).squeeze(-1)) + 0.35
        return self.linear(x_anti).squeeze(-1) / temp


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.drop(F.silu(self.fc1(h)))
        h = self.drop(self.fc2(h))
        return x + h


class PhysicsGuidedResNetMLP(nn.Module):
    """Exact antisymmetric Residual MLP with physics skip connection: `0.5*(g(B,R) - g(R,B))`."""

    def __init__(
        self,
        phys_dim: int,
        board_dim: int,
        sparse_dim: int,
        hidden_dim: int = 192,
        n_blocks: int = 2,
        dropout: float = 0.25,
        use_physics: bool = True,
    ) -> None:
        super().__init__()
        self.use_physics = use_physics
        self.sparse_proj = nn.Sequential(
            nn.Linear(max(1, sparse_dim), 64, bias=False),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        in_dim = (phys_dim if use_physics else 0) + board_dim + 64
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([_ResBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))
        self.phys_skip = nn.Linear(PHYSICS_ANTISYM_DIM, 1, bias=False) if use_physics else None

    def _raw_score(
        self, phys: torch.Tensor, board: torch.Tensor, sparse: torch.Tensor
    ) -> torch.Tensor:
        sp = self.sparse_proj(sparse) if sparse.shape[-1] > 0 else torch.zeros(
            board.shape[0], 64, device=board.device, dtype=board.dtype
        )
        parts = [phys, board, sp] if self.use_physics else [board, sp]
        h = self.in_proj(torch.cat(parts, dim=-1))
        for blk in self.blocks:
            h = blk(h)
        out = self.head(h).squeeze(-1)
        if self.phys_skip is not None:
            out = out + self.phys_skip(phys[:, :PHYSICS_ANTISYM_DIM]).squeeze(-1)
        return out

    def forward(
        self, phys: torch.Tensor, board: torch.Tensor, sparse: torch.Tensor
    ) -> torch.Tensor:
        s_fwd = self._raw_score(phys, board, sparse)
        s_rev = self._raw_score(_swap_physics_tensor(phys), _swap_board_tensor(board), -sparse)
        return 0.5 * (s_fwd - s_rev)


class ObliviousTreeLayer(nn.Module):
    """Differentiable CatBoost-style Oblivious Decision Tree Ensemble (NODE) layer."""

    def __init__(self, in_dim: int, num_trees: int = 48, depth: int = 4) -> None:
        super().__init__()
        self.num_trees = num_trees
        self.depth = depth
        self.feature_logits = nn.Parameter(torch.randn(num_trees, depth, in_dim) * 0.1)
        self.thresholds = nn.Parameter(torch.zeros(num_trees, depth))
        self.log_temps = nn.Parameter(torch.zeros(num_trees, depth))
        self.leaf_weights = nn.Parameter(torch.zeros(num_trees, 1 << depth))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D]
        w = F.softmax(self.feature_logits, dim=-1)  # [T, depth, D]
        proj = torch.einsum("bd,tkd->btk", x, w)  # [B, T, depth]
        temp = F.softplus(self.log_temps) + 0.1
        # Soft split probability p_right in (0, 1)
        p_right = torch.sigmoid((proj - self.thresholds.unsqueeze(0)) / temp.unsqueeze(0))
        p_left = 1.0 - p_right
        # Compute leaf probabilities over 2^depth leaves via Kronecker product
        probs = torch.stack([p_left[:, :, 0], p_right[:, :, 0]], dim=-1)  # [B, T, 2]
        for d in range(1, self.depth):
            pl = p_left[:, :, d : d + 1]
            pr = p_right[:, :, d : d + 1]
            probs = torch.cat([probs * pl, probs * pr], dim=-1)
        out = torch.sum(probs * self.leaf_weights.unsqueeze(0), dim=-1)  # [B, T]
        return out.mean(dim=-1)


class PhysicsGuidedNODE(nn.Module):
    """Antisymmetric Neural Oblivious Decision Ensemble over Physics + Board + Compact Sparse."""

    def __init__(
        self,
        phys_dim: int,
        board_dim: int,
        sparse_dim: int,
        num_trees: int = 64,
        depth: int = 4,
    ) -> None:
        super().__init__()
        self.sparse_compress = nn.Linear(max(1, sparse_dim), 24, bias=False)
        in_dim = phys_dim + board_dim + 24
        self.in_norm = nn.LayerNorm(in_dim)
        self.tree1 = ObliviousTreeLayer(in_dim, num_trees=num_trees, depth=depth)
        self.tree2 = ObliviousTreeLayer(in_dim, num_trees=num_trees // 2, depth=depth + 1)
        self.phys_skip = nn.Linear(PHYSICS_ANTISYM_DIM, 1, bias=False)

    def _raw_score(
        self, phys: torch.Tensor, board: torch.Tensor, sparse: torch.Tensor
    ) -> torch.Tensor:
        sp = (
            self.sparse_compress(sparse)
            if sparse.shape[-1] > 0
            else torch.zeros(board.shape[0], 24, device=board.device, dtype=board.dtype)
        )
        x = self.in_norm(torch.cat([phys, board, sp], dim=-1))
        return (
            self.tree1(x)
            + self.tree2(x)
            + self.phys_skip(phys[:, :PHYSICS_ANTISYM_DIM]).squeeze(-1)
        )

    def forward(
        self, phys: torch.Tensor, board: torch.Tensor, sparse: torch.Tensor
    ) -> torch.Tensor:
        s_fwd = self._raw_score(phys, board, sparse)
        s_rev = self._raw_score(_swap_physics_tensor(phys), _swap_board_tensor(board), -sparse)
        return 0.5 * (s_fwd - s_rev)


class PhysicsGuidedSetTransformer(nn.Module):
    """Cross-Team Unit Set-Transformer fused with Rust Simulator Physics Telemetry.

    Attends jointly over all Blue and Red units (each carrying learned champion/item/role
    embeddings, exact board `(row, col)`, static stats, and unit-level Rust physics telemetry),
    then pools Blue vs Red representations and fuses with global physics & trait summaries.
    Exact antisymmetry enforced via `0.5 * (h(B, R) - h(R, B))`.
    """

    def __init__(
        self,
        num_champs: int,
        num_items: int,
        num_traits: int,
        phys_dim: int,
        board_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.15,
        use_physics: bool = True,
    ) -> None:
        super().__init__()
        self.use_physics = use_physics
        self.champ_emb = nn.Embedding(num_champs, 32, padding_idx=0)
        self.item_emb = nn.Embedding(num_items, 24, padding_idx=0)
        self.role_emb = nn.Embedding(len(ROLE_VOCAB), 8)
        self.team_emb = nn.Linear(1, 16)

        # If use_physics=False (ablation), mask out the 12 per-unit physics telemetry channels (indices 16..27)
        unit_in = 32 + 24 + 8 + 16 + UNIT_CONT_DIM
        self.unit_proj = nn.Sequential(
            nn.Linear(unit_in, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.num_pool_heads = 4
        self.attn_pool = nn.Linear(d_model, self.num_pool_heads)
        self.pool_proj = nn.Sequential(
            nn.Linear(d_model * self.num_pool_heads, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        self.trait_proj = nn.Sequential(
            nn.Linear(num_traits, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
        )
        fusion_in = d_model * 2 + 48 + (phys_dim if use_physics else 0) + board_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(224, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )
        self.phys_skip = nn.Linear(PHYSICS_ANTISYM_DIM, 1, bias=False) if use_physics else None

    def _raw_score(
        self,
        phys: torch.Tensor,
        board: torch.Tensor,
        u_champ: torch.Tensor,
        u_items: torch.Tensor,
        u_role: torch.Tensor,
        u_team: torch.Tensor,
        u_mask: torch.Tensor,
        u_cont: torch.Tensor,
        b_traits: torch.Tensor,
        r_traits: torch.Tensor,
    ) -> torch.Tensor:
        c_e = self.champ_emb(u_champ)  # [B, 2M, 32]
        i_e = self.item_emb(u_items).sum(dim=2)  # [B, 2M, 24]
        r_e = self.role_emb(u_role)  # [B, 2M, 8]
        t_e = self.team_emb(u_team.unsqueeze(-1))  # [B, 2M, 16]
        uc = u_cont
        if not self.use_physics:
            uc = u_cont.clone()
            uc[..., 16:] = 0.0

        tok = self.unit_proj(torch.cat([c_e, i_e, r_e, t_e, uc], dim=-1))  # [B, 2M, D]
        key_pad = ~u_mask  # True = ignore
        # Safety: ensure at least 1 unmasked slot per row
        all_pad = key_pad.all(dim=1)
        if all_pad.any():
            key_pad = key_pad.clone()
            key_pad[all_pad, 0] = False

        h = self.encoder(tok, src_key_padding_mask=key_pad)  # [B, 2M, D]
        scores = self.attn_pool(h)  # [B, 2M, Q]

        def _team_pool(team_bool: torch.Tensor) -> torch.Tensor:
            tb = team_bool.unsqueeze(-1)  # [B, 2M, 1]
            w = scores.masked_fill(~tb, -1e4)
            alpha = F.softmax(w, dim=1) * tb.float()  # [B, 2M, Q]
            alpha = alpha / (alpha.sum(dim=1, keepdim=True) + 1e-6)
            pooled = torch.einsum("bmd,bmq->bqd", h, alpha).reshape(h.shape[0], -1)
            return self.pool_proj(pooled)

        blue_mask = u_mask & (u_team > 0)
        red_mask = u_mask & (u_team < 0)
        h_blue = _team_pool(blue_mask)
        h_red = _team_pool(red_mask)
        h_diff = h_blue - h_red
        h_sum = 0.5 * (h_blue + h_red)
        tr_diff = self.trait_proj(b_traits) - self.trait_proj(r_traits)

        parts = [h_diff, h_sum, tr_diff, board]
        if self.use_physics:
            parts.append(phys)
        out = self.fusion(torch.cat(parts, dim=-1)).squeeze(-1)
        if self.phys_skip is not None:
            out = out + self.phys_skip(phys[:, :PHYSICS_ANTISYM_DIM]).squeeze(-1)
        return out

    def forward(
        self,
        phys: torch.Tensor,
        board: torch.Tensor,
        u_champ: torch.Tensor,
        u_items: torch.Tensor,
        u_role: torch.Tensor,
        u_team: torch.Tensor,
        u_mask: torch.Tensor,
        u_cont: torch.Tensor,
        b_traits: torch.Tensor,
        r_traits: torch.Tensor,
    ) -> torch.Tensor:
        s_fwd = self._raw_score(
            phys, board, u_champ, u_items, u_role, u_team, u_mask, u_cont, b_traits, r_traits
        )
        sc, si, sr_t, st, sm, scu = _swap_unit_tensors(
            u_champ, u_items, u_role, u_team, u_mask, u_cont
        )
        s_rev = self._raw_score(
            _swap_physics_tensor(phys),
            _swap_board_tensor(board),
            sc,
            si,
            sr_t,
            st,
            sm,
            scu,
            r_traits,
            b_traits,
        )
        return 0.5 * (s_fwd - s_rev)


# ---------------------------------------------------------------------------
# Standardization & Training Utilities (Strictly fit on Train fold ONLY!)
# ---------------------------------------------------------------------------


@dataclass
class FeatureStandardizer:
    phys_mean: np.ndarray
    phys_std: np.ndarray
    board_mean: np.ndarray
    board_std: np.ndarray

    @classmethod
    def fit(cls, phys: np.ndarray, board: np.ndarray) -> "FeatureStandardizer":
        # Preserve antisymmetry: antisym features must keep mean=0 so sign flip stays exact!
        pm = np.zeros(phys.shape[1], dtype=np.float32)
        ps = np.ones(phys.shape[1], dtype=np.float32)
        pm[PHYSICS_ANTISYM_DIM:] = np.mean(phys[:, PHYSICS_ANTISYM_DIM:], axis=0)
        ps[:] = np.maximum(np.std(phys, axis=0), 1e-3)

        bm = np.zeros(board.shape[1], dtype=np.float32)
        bs = np.ones(board.shape[1], dtype=np.float32)
        bm[BOARD_ANTISYM_DIM:] = np.mean(board[:, BOARD_ANTISYM_DIM:], axis=0)
        bs[:] = np.maximum(np.std(board, axis=0), 1e-3)
        return cls(phys_mean=pm, phys_std=ps, board_mean=bm, board_std=bs)

    def transform_phys(self, phys: np.ndarray) -> np.ndarray:
        return np.clip((phys - self.phys_mean) / self.phys_std, -8.0, 8.0).astype(np.float32)

    def transform_board(self, board: np.ndarray) -> np.ndarray:
        return np.clip((board - self.board_mean) / self.board_std, -8.0, 8.0).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phys_mean": self.phys_mean.tolist(),
            "phys_std": self.phys_std.tolist(),
            "board_mean": self.board_mean.tolist(),
            "board_std": self.board_std.tolist(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FeatureStandardizer":
        return cls(
            phys_mean=np.asarray(d["phys_mean"], dtype=np.float32),
            phys_std=np.asarray(d["phys_std"], dtype=np.float32),
            board_mean=np.asarray(d["board_mean"], dtype=np.float32),
            board_std=np.asarray(d["board_std"], dtype=np.float32),
        )


def _train_torch_model(
    model: nn.Module,
    model_kind: str,
    ds: EncodedDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    std: FeatureStandardizer,
    *,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    patience: int = 8,
    swap_augment: bool = True,
) -> tuple[nn.Module, np.ndarray]:
    """Trains one fold model with early stopping on fold-val BCE and returns `(best_model, val_logits)`."""
    model = model.to(device)
    p_all = std.transform_phys(ds.phys)
    b_all = std.transform_board(ds.board)

    def _make_tensors(idxs: np.ndarray) -> tuple[torch.Tensor, ...]:
        return (
            torch.from_numpy(p_all[idxs]),
            torch.from_numpy(b_all[idxs]),
            torch.from_numpy(ds.sparse[idxs]),
            torch.from_numpy(ds.unit_champ_ids[idxs]),
            torch.from_numpy(ds.unit_item_ids[idxs]),
            torch.from_numpy(ds.unit_role_ids[idxs]),
            torch.from_numpy(ds.unit_team_sign[idxs]),
            torch.from_numpy(ds.unit_mask[idxs]),
            torch.from_numpy(ds.unit_cont[idxs]),
            torch.from_numpy(ds.blue_trait_vec[idxs]),
            torch.from_numpy(ds.red_trait_vec[idxs]),
            torch.from_numpy(ds.y[idxs]),
        )

    tr_tensors = _make_tensors(train_idx)
    va_tensors = _make_tensors(val_idx)
    tr_loader = DataLoader(TensorDataset(*tr_tensors), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(*va_tensors), batch_size=512, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    def _forward_batch(batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        p_b, b_b, s_b, uc, ui, ur, ut, um, uco, bt, rt = [t.to(device) for t in batch[:11]]
        if model_kind == "pure_physics":
            return model(p_b)
        if model_kind in ("linear", "mlp", "mlp_no_phys", "node"):
            return model(p_b, b_b, s_b)
        if model_kind in ("transformer", "transformer_no_phys"):
            return model(p_b, b_b, uc, ui, ur, ut, um, uco, bt, rt)
        raise ValueError(f"Unknown model_kind: {model_kind}")

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_logits = np.zeros(len(val_idx), dtype=np.float64)
    bad_epochs = 0

    for _ep in range(epochs):
        model.train()
        for batch in tr_loader:
            y_b = batch[11].to(device)
            # Random 50% swap augmentation during training (perfectly consistent with antisymmetry!)
            if swap_augment:
                p_b, b_b, s_b, uc, ui, ur, ut, um, uco, bt, rt = batch[:11]
                flip = torch.rand(len(y_b)) < 0.5
                if flip.any():
                    p_b = p_b.clone()
                    b_b = b_b.clone()
                    s_b = s_b.clone()
                    p_b[flip] = _swap_physics_tensor(p_b[flip])
                    b_b[flip] = _swap_board_tensor(b_b[flip])
                    s_b[flip] = -s_b[flip]
                    sc, si, sr_t, st_s, sm, scu = _swap_unit_tensors(
                        uc[flip], ui[flip], ur[flip], ut[flip], um[flip], uco[flip]
                    )
                    uc, ui, ur, ut, um, uco = (
                        uc.clone(), ui.clone(), ur.clone(), ut.clone(), um.clone(), uco.clone()
                    )
                    uc[flip], ui[flip], ur[flip], ut[flip], um[flip], uco[flip] = (
                        sc, si, sr_t, st_s, sm, scu
                    )
                    bt_new, rt_new = bt.clone(), rt.clone()
                    bt_new[flip], rt_new[flip] = rt[flip], bt[flip]
                    bt, rt = bt_new, rt_new
                    y_b = y_b.clone()
                    y_b[flip.to(device)] = 1.0 - y_b[flip.to(device)]
                batch = (p_b, b_b, s_b, uc, ui, ur, ut, um, uco, bt, rt, y_b)

            opt.zero_grad(set_to_none=True)
            logits = _forward_batch(batch)
            loss = F.binary_cross_entropy_with_logits(logits, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Eval on fold val
        model.eval()
        val_logits_chunks: list[np.ndarray] = []
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for batch in va_loader:
                y_v = batch[11].to(device)
                lg = _forward_batch(batch)
                val_loss_sum += float(F.binary_cross_entropy_with_logits(lg, y_v, reduction="sum").item())
                val_n += int(len(y_v))
                val_logits_chunks.append(lg.detach().cpu().numpy())
        v_loss = val_loss_sum / max(1, val_n)
        if v_loss < best_loss - 1e-5:
            best_loss = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = np.concatenate(val_logits_chunks).astype(np.float64)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val_logits


def _predict_torch_model(
    model: nn.Module,
    model_kind: str,
    ds: EncodedDataset,
    std: FeatureStandardizer,
    device: torch.device,
) -> np.ndarray:
    model = model.to(device)
    model.eval()
    p_all = std.transform_phys(ds.phys)
    b_all = std.transform_board(ds.board)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(p_all),
            torch.from_numpy(b_all),
            torch.from_numpy(ds.sparse),
            torch.from_numpy(ds.unit_champ_ids),
            torch.from_numpy(ds.unit_item_ids),
            torch.from_numpy(ds.unit_role_ids),
            torch.from_numpy(ds.unit_team_sign),
            torch.from_numpy(ds.unit_mask),
            torch.from_numpy(ds.unit_cont),
            torch.from_numpy(ds.blue_trait_vec),
            torch.from_numpy(ds.red_trait_vec),
        ),
        batch_size=512,
        shuffle=False,
    )
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            p_b, b_b, s_b, uc, ui, ur, ut, um, uco, bt, rt = [t.to(device) for t in batch]
            if model_kind == "pure_physics":
                lg = model(p_b)
            elif model_kind in ("linear", "mlp", "mlp_no_phys", "node"):
                lg = model(p_b, b_b, s_b)
            elif model_kind in ("transformer", "transformer_no_phys"):
                lg = model(p_b, b_b, uc, ui, ur, ut, um, uco, bt, rt)
            else:
                raise ValueError(model_kind)
            chunks.append(lg.detach().cpu().numpy())
    return np.concatenate(chunks).astype(np.float64) if chunks else np.array([], dtype=np.float64)


# ---------------------------------------------------------------------------
# Pure-NumPy Vectorized Second-Order Antisymmetric Histogram GBDT
# ---------------------------------------------------------------------------


def _swap_dense_phys_board(X: np.ndarray, phys_dim: int, board_dim: int) -> np.ndarray:
    """Swaps Blue <-> Red signs in concatenated `[phys, board, sparse_sub]` matrix."""
    out = X.copy()
    out[:, :PHYSICS_ANTISYM_DIM] = -out[:, :PHYSICS_ANTISYM_DIM]
    b0 = phys_dim
    out[:, b0 : b0 + BOARD_ANTISYM_DIM] = -out[:, b0 : b0 + BOARD_ANTISYM_DIM]
    sp0 = phys_dim + board_dim
    if sp0 < out.shape[1]:
        out[:, sp0:] = -out[:, sp0:]
    return out


class AntisymHistGBDT:
    """Exact antisymmetric XGBoost-style Newton Histogram GBDT in pure NumPy (zero external deps)."""

    def __init__(
        self,
        phys_dim: int,
        board_dim: int,
        *,
        n_estimators: int = 200,
        max_depth: int = 4,
        lr: float = 0.06,
        l2_reg: float = 12.0,
        min_child_hess: float = 8.0,
        n_bins: int = 63,
        colsample: float = 0.75,
        subsample: float = 0.80,
        seed: int = 20260,
    ) -> None:
        self.phys_dim = int(phys_dim)
        self.board_dim = int(board_dim)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.lr = float(lr)
        self.l2_reg = float(l2_reg)
        self.min_child_hess = float(min_child_hess)
        self.n_bins = int(n_bins)
        self.colsample = float(colsample)
        self.subsample = float(subsample)
        self.seed = int(seed)
        self.bin_edges: list[np.ndarray] = []
        self.trees: list[dict[str, Any]] = []
        self.sparse_cols: list[int] = []

    def _assemble_X(
        self,
        phys: np.ndarray,
        board: np.ndarray,
        sparse: np.ndarray,
    ) -> np.ndarray:
        if self.sparse_cols and sparse.shape[1] > 0:
            return np.concatenate([phys, board, sparse[:, self.sparse_cols]], axis=1).astype(np.float32)
        return np.concatenate([phys, board], axis=1).astype(np.float32)

    def _digitize(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        Xb = np.zeros((n, d), dtype=np.uint8)
        for j in range(d):
            edges = self.bin_edges[j]
            if len(edges) > 0:
                Xb[:, j] = np.searchsorted(edges, X[:, j], side="right").astype(np.uint8)
        return Xb

    def _build_tree(
        self,
        Xb: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        row_idx: np.ndarray,
        col_idx: np.ndarray,
        depth: int,
    ) -> dict[str, Any]:
        G_tot = float(np.sum(g[row_idx]))
        H_tot = float(np.sum(h[row_idx]))
        leaf_val = -G_tot / (H_tot + self.l2_reg)
        if depth >= self.max_depth or H_tot < 2.0 * self.min_child_hess or len(row_idx) < 16:
            return {"leaf": float(leaf_val)}

        parent_score = (G_tot * G_tot) / (H_tot + self.l2_reg)
        best_gain = 1e-4
        best_feat = -1
        best_bin = -1
        nb = self.n_bins + 1
        g_sub = g[row_idx]
        h_sub = h[row_idx]

        for j in col_idx:
            bins_j = Xb[row_idx, j]
            G_hist = np.bincount(bins_j, weights=g_sub, minlength=nb)
            H_hist = np.bincount(bins_j, weights=h_sub, minlength=nb)
            G_L = np.cumsum(G_hist[:-1])
            H_L = np.cumsum(H_hist[:-1])
            G_R = G_tot - G_L
            H_R = H_tot - H_L
            valid = (H_L >= self.min_child_hess) & (H_R >= self.min_child_hess)
            if not np.any(valid):
                continue
            gains = np.where(
                valid,
                (G_L * G_L) / (H_L + self.l2_reg)
                + (G_R * G_R) / (H_R + self.l2_reg)
                - parent_score,
                -1.0,
            )
            b_idx = int(np.argmax(gains))
            if gains[b_idx] > best_gain:
                best_gain = float(gains[b_idx])
                best_feat = int(j)
                best_bin = b_idx

        if best_feat < 0:
            return {"leaf": float(leaf_val)}

        left_mask = Xb[row_idx, best_feat] <= best_bin
        left_rows = row_idx[left_mask]
        right_rows = row_idx[~left_mask]
        if len(left_rows) == 0 or len(right_rows) == 0:
            return {"leaf": float(leaf_val)}

        return {
            "feat": best_feat,
            "bin": best_bin,
            "left": self._build_tree(Xb, g, h, left_rows, col_idx, depth + 1),
            "right": self._build_tree(Xb, g, h, right_rows, col_idx, depth + 1),
        }

    @staticmethod
    def _eval_tree(tree: Mapping[str, Any], Xb: np.ndarray) -> np.ndarray:
        out = np.empty(Xb.shape[0], dtype=np.float64)
        stack: list[tuple[Mapping[str, Any], np.ndarray]] = [
            (tree, np.arange(Xb.shape[0], dtype=np.int64))
        ]
        while stack:
            node, idx = stack.pop()
            if "leaf" in node:
                out[idx] = float(node["leaf"])
            else:
                m = Xb[idx, int(node["feat"])] <= int(node["bin"])
                if np.any(m):
                    stack.append((node["left"], idx[m]))
                if np.any(~m):
                    stack.append((node["right"], idx[~m]))
        return out

    def fit(
        self,
        phys_tr: np.ndarray,
        board_tr: np.ndarray,
        sparse_tr: np.ndarray,
        y_tr: np.ndarray,
        phys_va: np.ndarray,
        board_va: np.ndarray,
        sparse_va: np.ndarray,
        y_va: np.ndarray,
        *,
        max_sparse_cols: int = 96,
        patience: int = 35,
    ) -> np.ndarray:
        """Fits antisymmetric Histogram GBDT with 2x swap augmentation and early stopping on fold Val."""
        rng = np.random.default_rng(self.seed)
        if sparse_tr.shape[1] > 0:
            freq = np.sum(np.abs(sparse_tr) > 0, axis=0)
            top_k = min(max_sparse_cols, int(sparse_tr.shape[1]))
            self.sparse_cols = [int(i) for i in np.argsort(-freq)[:top_k]]
        else:
            self.sparse_cols = []

        X_tr_raw = self._assemble_X(phys_tr, board_tr, sparse_tr)
        X_tr_sw = _swap_dense_phys_board(X_tr_raw, self.phys_dim, self.board_dim)
        X_aug = np.vstack([X_tr_raw, X_tr_sw])
        y_aug = np.concatenate([y_tr.astype(np.float64), 1.0 - y_tr.astype(np.float64)])

        X_va_fwd = self._assemble_X(phys_va, board_va, sparse_va)
        X_va_rev = _swap_dense_phys_board(X_va_fwd, self.phys_dim, self.board_dim)
        y_va_f = y_va.astype(np.float64)

        # Quantile bin edges from augmented training data
        qs = np.linspace(1.0 / self.n_bins, 1.0 - 1.0 / self.n_bins, self.n_bins - 1) * 100.0
        self.bin_edges = []
        for j in range(X_aug.shape[1]):
            col = X_aug[:, j]
            if float(np.std(col)) < 1e-8:
                self.bin_edges.append(np.array([], dtype=np.float32))
            else:
                edges = np.unique(np.percentile(col, qs).astype(np.float32))
                self.bin_edges.append(edges)

        Xb_tr = self._digitize(X_aug)
        Xb_va_fwd = self._digitize(X_va_fwd)
        Xb_va_rev = self._digitize(X_va_rev)

        F_tr = np.zeros(len(y_aug), dtype=np.float64)
        F_va_fwd = np.zeros(len(y_va_f), dtype=np.float64)
        F_va_rev = np.zeros(len(y_va_f), dtype=np.float64)

        n_rows, n_cols = Xb_tr.shape
        n_sub_rows = max(16, int(round(self.subsample * n_rows)))
        n_sub_cols = max(8, int(round(self.colsample * n_cols)))

        self.trees = []
        best_loss = float("inf")
        best_n_trees = 0
        best_va_logits = np.zeros(len(y_va_f), dtype=np.float64)
        no_improve = 0

        for t in range(self.n_estimators):
            p = 1.0 / (1.0 + np.exp(-np.clip(F_tr, -20.0, 20.0)))
            g = p - y_aug
            h = np.maximum(p * (1.0 - p), 1e-4)

            row_idx = rng.choice(n_rows, size=n_sub_rows, replace=False)
            col_idx = rng.choice(n_cols, size=n_sub_cols, replace=False)
            tree = self._build_tree(Xb_tr, g, h, row_idx, col_idx, 0)
            self.trees.append(tree)

            F_tr += self.lr * self._eval_tree(tree, Xb_tr)
            F_va_fwd += self.lr * self._eval_tree(tree, Xb_va_fwd)
            F_va_rev += self.lr * self._eval_tree(tree, Xb_va_rev)
            va_lg = 0.5 * (F_va_fwd - F_va_rev)

            pv = 1.0 / (1.0 + np.exp(-np.clip(va_lg, -20.0, 20.0)))
            pv = np.clip(pv, 1e-6, 1.0 - 1e-6)
            v_loss = float(-np.mean(y_va_f * np.log(pv) + (1.0 - y_va_f) * np.log(1.0 - pv)))
            if v_loss < best_loss - 1e-5:
                best_loss = v_loss
                best_n_trees = t + 1
                best_va_logits = va_lg.copy()
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        self.trees = self.trees[:best_n_trees]
        return best_va_logits

    def predict_logits(
        self,
        phys: np.ndarray,
        board: np.ndarray,
        sparse: np.ndarray,
    ) -> np.ndarray:
        if not self.trees:
            return np.zeros(phys.shape[0], dtype=np.float64)
        X_fwd = self._assemble_X(phys, board, sparse)
        X_rev = _swap_dense_phys_board(X_fwd, self.phys_dim, self.board_dim)
        Xb_fwd = self._digitize(X_fwd)
        Xb_rev = self._digitize(X_rev)
        F_fwd = np.zeros(X_fwd.shape[0], dtype=np.float64)
        F_rev = np.zeros(X_rev.shape[0], dtype=np.float64)
        for tree in self.trees:
            F_fwd += self.lr * self._eval_tree(tree, Xb_fwd)
            F_rev += self.lr * self._eval_tree(tree, Xb_rev)
        return 0.5 * (F_fwd - F_rev)

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "phys_dim": self.phys_dim,
            "board_dim": self.board_dim,
            "lr": self.lr,
            "n_bins": self.n_bins,
            "sparse_cols": self.sparse_cols,
            "bin_edges": [e.tolist() for e in self.bin_edges],
            "trees": self.trees,
        }

    @classmethod
    def from_state_dict(cls, d: Mapping[str, Any]) -> "AntisymHistGBDT":
        obj = cls(
            phys_dim=int(d["phys_dim"]),
            board_dim=int(d["board_dim"]),
            lr=float(d["lr"]),
            n_bins=int(d["n_bins"]),
        )
        obj.sparse_cols = [int(i) for i in d["sparse_cols"]]
        obj.bin_edges = [np.asarray(e, dtype=np.float32) for e in d["bin_edges"]]
        obj.trees = list(d["trees"])
        return obj


# ---------------------------------------------------------------------------
# OOF Logit Stacker & Stage-Conditioned Temperature Calibrator (Fit on OOF!)
# ---------------------------------------------------------------------------


def fit_logit_stacker(
    oof_logits_dict: Mapping[str, np.ndarray],
    y: np.ndarray,
    *,
    stages: Optional[np.ndarray] = None,
    allow_intercept: bool = False,
) -> dict[str, Any]:
    """Fits non-negative convex weights + stage-aware temperature scaling on OOF model logits."""
    names = sorted(oof_logits_dict.keys())
    L = np.stack([np.asarray(oof_logits_dict[k], dtype=np.float64) for k in names], axis=1)  # [N, K]
    y_t = torch.from_numpy(np.asarray(y, dtype=np.float32))
    L_t = torch.from_numpy(L.astype(np.float32))
    use_stage = stages is not None and len(stages) == len(y)
    st_t = (
        torch.from_numpy(((np.asarray(stages, dtype=np.float32) - 3.0) / 2.0))
        if use_stage
        else torch.zeros(len(y), dtype=torch.float32)
    )

    raw_w = nn.Parameter(torch.zeros(len(names)))
    log_scale = nn.Parameter(torch.zeros(1))
    stage_slope = nn.Parameter(torch.zeros(1))
    bias = nn.Parameter(torch.zeros(1))
    params = [raw_w, log_scale] + ([stage_slope] if use_stage else []) + ([bias] if allow_intercept else [])
    opt = torch.optim.LBFGS(params, lr=0.5, max_iter=120)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        w = F.softmax(raw_w, dim=0)
        scale = torch.exp((log_scale + (stage_slope * st_t if use_stage else 0.0)).clamp(-2.0, 2.0))
        logits = scale * (L_t @ w) + (bias if allow_intercept else 0.0)
        loss = (
            F.binary_cross_entropy_with_logits(logits, y_t)
            + 1e-4 * (log_scale ** 2).sum()
            + 5e-4 * (stage_slope ** 2).sum()
        )
        loss.backward()
        return loss

    opt.step(_closure)
    with torch.no_grad():
        weights = F.softmax(raw_w, dim=0).cpu().numpy().tolist()
        log_sc = float(log_scale.item())
        st_sl = float(stage_slope.item()) if use_stage else 0.0
        b_val = float(bias.item()) if allow_intercept else 0.0
    return {
        "model_names": names,
        "weights": {n: round(float(w), 6) for n, w in zip(names, weights)},
        "scale": round(float(math.exp(max(-2.0, min(2.0, log_sc)))), 6),
        "log_scale": round(log_sc, 6),
        "stage_slope": round(st_sl, 6),
        "bias": round(b_val, 6),
    }


def apply_logit_stacker(
    logits_dict: Mapping[str, np.ndarray],
    stacker: Mapping[str, Any],
    *,
    stages: Optional[np.ndarray] = None,
) -> np.ndarray:
    names = list(stacker["model_names"])
    weights = stacker["weights"]
    log_sc = float(stacker.get("log_scale", math.log(max(1e-3, float(stacker["scale"])))))
    st_sl = float(stacker.get("stage_slope", 0.0))
    bias = float(stacker.get("bias", 0.0))
    total = np.zeros_like(np.asarray(logits_dict[names[0]], dtype=np.float64))
    for n in names:
        total += float(weights[n]) * np.asarray(logits_dict[n], dtype=np.float64)
    if stages is not None and abs(st_sl) > 1e-9:
        st_norm = (np.asarray(stages, dtype=np.float64) - 3.0) / 2.0
        scale = np.exp(np.clip(log_sc + st_sl * st_norm, -2.0, 2.0))
    else:
        scale = math.exp(max(-2.0, min(2.0, log_sc)))
    z = np.clip(scale * total + bias, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Full Training, Validation & Reproducible Bundle Runner
# ---------------------------------------------------------------------------


def _instantiate_model(
    model_kind: str,
    vocab: EntityVocab,
    phys_dim: int,
    board_dim: int,
    sparse_dim: int,
    n_traits: int,
) -> nn.Module:
    if model_kind == "pure_physics":
        return PurePhysicsLatentCalibrator(phys_dim=phys_dim)
    if model_kind == "linear":
        return AntisymLinearResidual(phys_dim, board_dim, sparse_dim)
    if model_kind == "mlp":
        return PhysicsGuidedResNetMLP(phys_dim, board_dim, sparse_dim, hidden_dim=192, n_blocks=2, dropout=0.25, use_physics=True)
    if model_kind == "mlp_no_phys":
        return PhysicsGuidedResNetMLP(phys_dim, board_dim, sparse_dim, hidden_dim=192, n_blocks=2, dropout=0.25, use_physics=False)
    if model_kind == "node":
        return PhysicsGuidedNODE(phys_dim, board_dim, sparse_dim, num_trees=64, depth=4)
    if model_kind == "transformer":
        return PhysicsGuidedSetTransformer(
            num_champs=len(vocab.champ_to_idx),
            num_items=len(vocab.item_to_idx),
            num_traits=n_traits,
            phys_dim=phys_dim,
            board_dim=board_dim,
            d_model=192,
            n_heads=6,
            n_layers=4,
            dropout=0.18,
            use_physics=True,
        )
    if model_kind == "transformer_no_phys":
        return PhysicsGuidedSetTransformer(
            num_champs=len(vocab.champ_to_idx),
            num_items=len(vocab.item_to_idx),
            num_traits=n_traits,
            phys_dim=phys_dim,
            board_dim=board_dim,
            d_model=192,
            n_heads=6,
            n_layers=4,
            dropout=0.18,
            use_physics=False,
        )
    raise ValueError(f"Unknown model_kind: {model_kind}")


def train_and_evaluate_calibrators(
    data_dir: str | Path,
    train_records: Sequence[MacroCombatRecord],
    train_sim: Mapping[str, CombatSimResult],
    val_records: Sequence[MacroCombatRecord],
    val_sim: Mapping[str, CombatSimResult],
    out_dir: str | Path,
    *,
    n_folds: int = 5,
    epochs: int = 35,
    batch_size: int = 256,
    seed: int = 20260,
    include_board_only_ablation: bool = True,
    device_str: Optional[str] = None,
) -> dict[str, Any]:
    """Trains Track A (Pure Physics) + Track B (Hybrid Residual Zoo + OOF Stack) on Train, evaluates on Val.

    Saves complete reproducible checkpoint bundle (`calibrator_bundle.pt` + `calibrator_manifest.json`)
    so `@verifier` can independently run exact inference on the locked Holdout Test split!
    """
    assert_disjoint_splits({"train": train_records, "val": val_records})
    _set_deterministic_seed(seed)
    t0 = time.perf_counter()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    dp = load_datapack_context(Path(data_dir))
    resolver = DatapackAliasResolver(dp)
    vocab = build_entity_vocab(train_records, dp, resolver, min_sparse_count=10)

    ds_train = encode_records_leakage_free(train_records, train_sim, dp, resolver, vocab)
    ds_val = encode_records_leakage_free(val_records, val_sim, dp, resolver, vocab)

    if len(ds_train.y) < max(20, n_folds * 4):
        raise ValueError(f"Not enough simulated Train combats for {n_folds}-fold CV: {len(ds_train.y)}")

    folds = make_uuid_group_folds(ds_train.match_uuids, n_folds=n_folds, seed=seed)
    n_phys = ds_train.phys.shape[1]
    n_board = ds_train.board.shape[1]
    n_sparse = ds_train.sparse.shape[1]
    n_traits = ds_train.blue_trait_vec.shape[1]

    model_specs: list[tuple[str, dict[str, Any]]] = [
        ("pure_physics", {"lr": 3e-2, "wd": 1e-3, "epochs": max(25, epochs)}),
        ("linear", {"lr": 8e-3, "wd": 2e-2, "epochs": max(25, epochs)}),
        ("mlp", {"lr": 1.5e-3, "wd": 2e-2, "epochs": epochs}),
        ("node", {"lr": 3e-3, "wd": 1e-2, "epochs": epochs}),
        ("transformer", {"lr": 1.2e-3, "wd": 1.5e-2, "epochs": epochs}),
    ]
    if include_board_only_ablation:
        model_specs.append(("transformer_no_phys", {"lr": 1.2e-3, "wd": 1.5e-2, "epochs": epochs}))

    all_model_names = [m for m, _ in model_specs] + ["gbdt"]
    oof_logits: dict[str, np.ndarray] = {m: np.zeros(len(ds_train.y), dtype=np.float64) for m in all_model_names}
    val_logits_folds: dict[str, list[np.ndarray]] = {m: [] for m in all_model_names}
    saved_fold_states: dict[str, list[dict[str, Any]]] = {m: [] for m in all_model_names}
    fold_standardizers: list[dict[str, Any]] = []

    gbdt_n_trees = 220 if epochs >= 15 else 25
    gbdt_depth = 5 if epochs >= 15 else 3
    gbdt_lr = 0.055 if epochs >= 15 else 0.08
    gbdt_max_sp = 128 if epochs >= 15 else 64

    for f in range(n_folds):
        f_t0 = time.perf_counter()
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        std = FeatureStandardizer.fit(ds_train.phys[tr_idx], ds_train.board[tr_idx])
        fold_standardizers.append(std.to_dict())

        for m_kind, hparams in model_specs:
            _set_deterministic_seed(seed + f * 97 + hash(m_kind) % 997)
            net = _instantiate_model(m_kind, vocab, n_phys, n_board, n_sparse, n_traits)
            net, fold_oof_lg = _train_torch_model(
                net,
                m_kind,
                ds_train,
                tr_idx,
                va_idx,
                std,
                device=device,
                epochs=hparams["epochs"],
                batch_size=batch_size,
                lr=hparams["lr"],
                weight_decay=hparams["wd"],
                patience=8,
                swap_augment=True,
            )
            oof_logits[m_kind][va_idx] = fold_oof_lg
            v_lg = _predict_torch_model(net, m_kind, ds_val, std, device)
            val_logits_folds[m_kind].append(v_lg)
            saved_fold_states[m_kind].append(
                {k: v.detach().cpu() for k, v in net.state_dict().items()}
            )

        # Train pure-NumPy AntisymHistGBDT on standardized fold data
        p_all = std.transform_phys(ds_train.phys)
        b_all = std.transform_board(ds_train.board)
        gbdt = AntisymHistGBDT(
            phys_dim=n_phys,
            board_dim=n_board,
            n_estimators=gbdt_n_trees,
            max_depth=gbdt_depth,
            lr=gbdt_lr,
            l2_reg=15.0,
            colsample=0.65,
            subsample=0.75,
            seed=seed + f * 131,
        )
        gbdt_oof_lg = gbdt.fit(
            p_all[tr_idx],
            b_all[tr_idx],
            ds_train.sparse[tr_idx],
            ds_train.y[tr_idx],
            p_all[va_idx],
            b_all[va_idx],
            ds_train.sparse[va_idx],
            ds_train.y[va_idx],
            max_sparse_cols=gbdt_max_sp,
        )
        oof_logits["gbdt"][va_idx] = gbdt_oof_lg
        val_logits_folds["gbdt"].append(
            gbdt.predict_logits(
                std.transform_phys(ds_val.phys),
                std.transform_board(ds_val.board),
                ds_val.sparse,
            )
        )
        saved_fold_states["gbdt"].append(gbdt.to_state_dict())
        if epochs >= 15:
            p_tf = 1.0 / (1.0 + np.exp(-np.clip(oof_logits["transformer"][va_idx], -20, 20)))
            p_gb = 1.0 / (1.0 + np.exp(-np.clip(gbdt_oof_lg, -20, 20)))
            m_tf = compute_binary_classification_metrics(ds_train.y[va_idx], p_tf)
            m_gb = compute_binary_classification_metrics(ds_train.y[va_idx], p_gb)
            print(
                f"[Fold {f+1}/{n_folds}] {time.perf_counter()-f_t0:.1f}s | "
                f"TF Acc={m_tf['accuracy']:.4f} AUC={m_tf['roc_auc']:.4f} | "
                f"GBDT Acc={m_gb['accuracy']:.4f} AUC={m_gb['roc_auc']:.4f}",
                flush=True,
            )

    val_logits_mean: dict[str, np.ndarray] = {
        m: np.mean(np.stack(chunks, axis=0), axis=0) for m, chunks in val_logits_folds.items()
    }

    # Fit Track B hybrid stacker strictly on Train OOF logits (excluding pure_physics & no_phys ablation)
    hybrid_members = ["linear", "mlp", "node", "transformer", "gbdt"]
    hybrid_stacker = fit_logit_stacker(
        {m: oof_logits[m] for m in hybrid_members},
        ds_train.y,
        stages=ds_train.stages,
        allow_intercept=False,
    )
    # Also fit pure-physics stage-conditioned temperature calibration strictly on Train OOF
    phys_stacker = fit_logit_stacker(
        {"pure_physics": oof_logits["pure_physics"]},
        ds_train.y,
        stages=ds_train.stages,
        allow_intercept=False,
    )

    # Evaluate every model cleanly on Val
    val_reports: dict[str, Any] = {}
    val_preds_map: dict[str, dict[str, float]] = {}

    # 0. Raw uncalibrated Pure Rust Sim
    raw_sim_val_preds = {cid: float(val_sim[cid].blue_win_rate) for cid in ds_val.combat_ids}
    val_reports["pure_rust_sim_raw"] = evaluate_predictions(
        val_records, raw_sim_val_preds, sim_results=val_sim, dp=dp, model_name="pure_rust_sim_raw"
    )

    # 1. Calibrated Pure Physics (Track A)
    p_phys_val = apply_logit_stacker(
        {"pure_physics": val_logits_mean["pure_physics"]}, phys_stacker, stages=ds_val.stages
    )
    val_preds_map["calibrated_pure_physics"] = {
        cid: float(p) for cid, p in zip(ds_val.combat_ids, p_phys_val)
    }
    val_reports["calibrated_pure_physics"] = evaluate_predictions(
        val_records,
        val_preds_map["calibrated_pure_physics"],
        sim_results=val_sim,
        dp=dp,
        model_name="calibrated_pure_physics",
    )

    # 2. Individual models
    for m_kind in all_model_names:
        if m_kind == "pure_physics":
            continue
        p_m = 1.0 / (1.0 + np.exp(-np.clip(val_logits_mean[m_kind], -20.0, 20.0)))
        val_preds_map[m_kind] = {cid: float(p) for cid, p in zip(ds_val.combat_ids, p_m)}
        val_reports[m_kind] = evaluate_predictions(
            val_records, val_preds_map[m_kind], sim_results=val_sim, dp=dp, model_name=m_kind
        )

    # 3. Hybrid Stacked Ensemble (Track B)
    p_hyb_val = apply_logit_stacker(
        {m: val_logits_mean[m] for m in hybrid_members}, hybrid_stacker, stages=ds_val.stages
    )
    val_preds_map["hybrid_sim_to_real_ensemble"] = {
        cid: float(p) for cid, p in zip(ds_val.combat_ids, p_hyb_val)
    }
    val_reports["hybrid_sim_to_real_ensemble"] = evaluate_predictions(
        val_records,
        val_preds_map["hybrid_sim_to_real_ensemble"],
        sim_results=val_sim,
        dp=dp,
        model_name="hybrid_sim_to_real_ensemble",
    )

    # Save reproducible bundle for independent Holdout evaluation & @verifier audit
    bundle_path = out_path / "calibrator_bundle.pt"
    torch.save(
        {
            "schema_version": 2,
            "timestamp_utc": utc_now_iso(),
            "data_dir": str(data_dir),
            "n_folds": n_folds,
            "seed": seed,
            "vocab": vocab.to_dict(),
            "fold_standardizers": fold_standardizers,
            "model_dims": {
                "n_phys": n_phys,
                "n_board": n_board,
                "n_sparse": n_sparse,
                "n_traits": n_traits,
            },
            "model_kinds": all_model_names,
            "fold_states": saved_fold_states,
            "phys_stacker": phys_stacker,
            "hybrid_stacker": hybrid_stacker,
            "feature_manifest": {
                "physics_features": list(PHYSICS_FEATURE_NAMES),
                "board_features": list(BOARD_DIFF_FEATURE_NAMES),
                "unit_cont_dim": UNIT_CONT_DIM,
                "sparse_feature_count": n_sparse,
                "zero_leakage_guarantee": (
                    "All inputs extracted strictly via MacroCombatRecord.to_precombat_view() "
                    "+ pure Rust forward CombatSimResult, verified by assert_no_forbidden_fields."
                ),
            },
        },
        bundle_path,
    )

    # Summary leaderboard on Val
    leaderboard = []
    for name, rep in val_reports.items():
        ov = rep["overall"]
        strat = ov.get("stratified_confidence", {})
        leaderboard.append(
            {
                "model": name,
                "n": ov.get("n"),
                "accuracy": ov.get("accuracy"),
                "roc_auc": ov.get("roc_auc"),
                "brier": ov.get("brier"),
                "log_loss": ov.get("log_loss"),
                "ece_10": ov.get("ece_10"),
                "g5_winner_ci": ov.get("g5_winner_ci"),
                "acc_conf_70": (strat.get("conf>=0.70") or {}).get("accuracy"),
                "cov_conf_70": (strat.get("conf>=0.70") or {}).get("coverage"),
                "acc_conf_80": (strat.get("conf>=0.80") or {}).get("accuracy"),
                "cov_conf_80": (strat.get("conf>=0.80") or {}).get("coverage"),
                "acc_conf_90": (strat.get("conf>=0.90") or {}).get("accuracy"),
                "cov_conf_90": (strat.get("conf>=0.90") or {}).get("coverage"),
                "bayes_ceiling_probs": ov.get("bayes_ceiling_from_probs"),
                "bayes_ceiling_bins": ov.get("bayes_ceiling_from_reliability_bins"),
            }
        )

    summary = {
        "timestamp_utc": utc_now_iso(),
        "device": str(device),
        "train_n": int(len(ds_train.y)),
        "val_n": int(len(ds_val.y)),
        "n_folds": n_folds,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "bundle_path": str(bundle_path),
        "phys_stacker": phys_stacker,
        "hybrid_stacker": hybrid_stacker,
        "val_leaderboard": leaderboard,
        "val_reports": val_reports,
        "feature_manifest": {
            "physics_features": list(PHYSICS_FEATURE_NAMES),
            "board_features": list(BOARD_DIFF_FEATURE_NAMES),
            "sparse_feature_count": n_sparse,
            "sparse_features_sample": vocab.sparse_names[:40],
        },
    }
    (out_path / "val_calibrator_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def evaluate_bundle_on_split(
    bundle_path: str | Path,
    data_dir: str | Path,
    records: Sequence[MacroCombatRecord],
    sim_results: Mapping[str, CombatSimResult],
    *,
    split_name: str = "holdout_test",
    out_dir: Optional[str | Path] = None,
    device_str: Optional[str] = None,
) -> dict[str, Any]:
    """Independently loads a locked `calibrator_bundle.pt` and evaluates on an untouched split (e.g. Holdout Test)."""
    device = torch.device(
        device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    dp = load_datapack_context(Path(data_dir))
    resolver = DatapackAliasResolver(dp)
    vocab = EntityVocab.from_dict(bundle["vocab"])
    dims = bundle["model_dims"]

    ds = encode_records_leakage_free(records, sim_results, dp, resolver, vocab)
    fold_stds = [FeatureStandardizer.from_dict(s) for s in bundle["fold_standardizers"]]
    n_folds = int(bundle["n_folds"])
    model_kinds: list[str] = list(bundle["model_kinds"])
    fold_states = bundle["fold_states"]

    logits_mean: dict[str, np.ndarray] = {}
    for m_kind in model_kinds:
        fold_preds: list[np.ndarray] = []
        for f in range(n_folds):
            if m_kind == "gbdt":
                gbdt = AntisymHistGBDT.from_state_dict(fold_states[m_kind][f])
                fold_preds.append(
                    gbdt.predict_logits(
                        fold_stds[f].transform_phys(ds.phys),
                        fold_stds[f].transform_board(ds.board),
                        ds.sparse,
                    )
                )
            else:
                net = _instantiate_model(
                    m_kind,
                    vocab,
                    dims["n_phys"],
                    dims["n_board"],
                    dims["n_sparse"],
                    dims["n_traits"],
                )
                net.load_state_dict(fold_states[m_kind][f])
                fold_preds.append(_predict_torch_model(net, m_kind, ds, fold_stds[f], device))
        logits_mean[m_kind] = np.mean(np.stack(fold_preds, axis=0), axis=0)

    # Assemble all evaluation views honestly
    reports: dict[str, Any] = {}
    raw_preds = {cid: float(sim_results[cid].blue_win_rate) for cid in ds.combat_ids}
    reports["pure_rust_sim_raw"] = evaluate_predictions(
        records, raw_preds, sim_results=sim_results, dp=dp, model_name="pure_rust_sim_raw"
    )

    p_phys = apply_logit_stacker(
        {"pure_physics": logits_mean["pure_physics"]}, bundle["phys_stacker"], stages=ds.stages
    )
    phys_preds = {cid: float(p) for cid, p in zip(ds.combat_ids, p_phys)}
    reports["calibrated_pure_physics"] = evaluate_predictions(
        records, phys_preds, sim_results=sim_results, dp=dp, model_name="calibrated_pure_physics"
    )

    for m_kind in model_kinds:
        if m_kind == "pure_physics":
            continue
        p_m = 1.0 / (1.0 + np.exp(-np.clip(logits_mean[m_kind], -20.0, 20.0)))
        reports[m_kind] = evaluate_predictions(
            records,
            {cid: float(p) for cid, p in zip(ds.combat_ids, p_m)},
            sim_results=sim_results,
            dp=dp,
            model_name=m_kind,
        )

    hybrid_members = list(bundle["hybrid_stacker"]["model_names"])
    p_hyb = apply_logit_stacker(
        {m: logits_mean[m] for m in hybrid_members}, bundle["hybrid_stacker"], stages=ds.stages
    )
    hyb_preds = {cid: float(p) for cid, p in zip(ds.combat_ids, p_hyb)}
    reports["hybrid_sim_to_real_ensemble"] = evaluate_predictions(
        records,
        hyb_preds,
        sim_results=sim_results,
        dp=dp,
        model_name="hybrid_sim_to_real_ensemble",
    )

    result = {
        "split_name": split_name,
        "timestamp_utc": utc_now_iso(),
        "bundle_path": str(bundle_path),
        "n_evaluated": int(len(ds.combat_ids)),
        "feature_manifest": bundle.get("feature_manifest", {}),
        "reports": reports,
    }

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / f"{split_name}_full_report.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        # Render concise Markdown comparison across all views
        md_lines = [
            f"# Macro-G5 {split_name} Full Evaluation Report",
            "",
            "| View / Model | n | Acc | ROC-AUC | Brier | LogLoss | ECE(10) | G5 CI | Conf>=0.70 Acc (Cov) | Conf>=0.80 Acc (Cov) | Conf>=0.85 Acc (Cov) | Conf>=0.90 Acc (Cov) | Bayes Ceiling (Probs / Bins) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for mname, rep in reports.items():
            ov = rep["overall"]
            st = ov.get("stratified_confidence", {})
            c70 = st.get("conf>=0.70") or {}
            c80 = st.get("conf>=0.80") or {}
            c85 = st.get("conf>=0.85") or {}
            c90 = st.get("conf>=0.90") or {}
            def _fc(c: Mapping[str, Any]) -> str:
                if not c or c.get("accuracy") is None:
                    return "N/A"
                return f"{c['accuracy']:.4f} ({c['coverage']*100:.1f}%)"
            md_lines.append(
                f"| `{mname}` | {ov['n']} | `{ov['accuracy']:.4f}` | `{ov['roc_auc']:.4f}` | "
                f"`{ov['brier']:.4f}` | `{ov['log_loss']:.4f}` | `{ov['ece_10']:.4f}` | "
                f"`{ov['g5_winner_ci']:.4f}` | {_fc(c70)} | {_fc(c80)} | {_fc(c85)} | {_fc(c90)} | "
                f"`{ov['bayes_ceiling_from_probs']:.4f}` / `{ov['bayes_ceiling_from_reliability_bins']:.4f}` |"
            )
        # Append MetaTFT reference row if present
        mc = reports["hybrid_sim_to_real_ensemble"].get("metatft_comparison", {})
        if mc.get("matched_rows", 0) > 0:
            meta = mc["metatft_reference_baseline"]
            st = meta.get("stratified_confidence", {})
            def _fc2(c: Mapping[str, Any]) -> str:
                if not c or c.get("accuracy") is None:
                    return "N/A"
                return f"{c['accuracy']:.4f} ({c['coverage']*100:.1f}%)"
            g5_meta = f"`{meta['g5_winner_ci']:.4f}`" if meta.get("g5_winner_ci") is not None else "N/A"
            md_lines.append(
                f"| `metatft_reference (matched n={meta['n']})` | {meta['n']} | `{meta['accuracy']:.4f}` | "
                f"`{meta['roc_auc']:.4f}` | `{meta['brier']:.4f}` | `{meta['log_loss']:.4f}` | "
                f"`{meta['ece_10']:.4f}` | {g5_meta} | {_fc2(st.get('conf>=0.70') or {})} | "
                f"{_fc2(st.get('conf>=0.80') or {})} | {_fc2(st.get('conf>=0.85') or {})} | {_fc2(st.get('conf>=0.90') or {})} | "
                f"`{meta['bayes_ceiling_from_probs']:.4f}` / `{meta['bayes_ceiling_from_reliability_bins']:.4f}` |"
            )
        md_lines.append("")
        md_lines.append(render_macro_g5_markdown(reports["pure_rust_sim_raw"]))
        md_lines.append(render_macro_g5_markdown(reports["hybrid_sim_to_real_ensemble"]))
        (out_p / f"{split_name}_full_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    return result


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m autotft_flywheel.residual_calibrator",
        description="Train/evaluate leakage-free physics calibrator & Set-Transformer sim-to-real residual models.",
    )
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train-file", default=None)
    ap.add_argument("--extra-train-files", nargs="*", default=[], help="Additional lobby-disjoint Train JSONL slices")
    ap.add_argument("--val-file", default=None)
    ap.add_argument("--eval-file", default=None, help="Locked split file to evaluate an existing --bundle on")
    ap.add_argument("--eval-split-name", default="holdout_test")
    ap.add_argument("--bundle", default=None, help="Path to saved calibrator_bundle.pt for inference-only evaluation")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--config-overrides", default=None)
    ap.add_argument("--num-runs", type=int, default=100)
    ap.add_argument("--base-seed", type=int, default=20260)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--allow-partial-items", action="store_true")
    ap.add_argument("--mirror-red-col", action="store_true")
    ap.add_argument("--latent-probe-sigma", type=float, default=0.18)
    args = ap.parse_args(argv)

    ovr = json.loads(Path(args.config_overrides).read_text(encoding="utf-8")) if args.config_overrides else None
    cache_dir = Path(args.cache_dir) if args.cache_dir else (Path(args.out_dir) / "sim_cache")
    runner = MacroSimRunner(args.data_dir, cache_dir=cache_dir)

    if args.bundle and args.eval_file:
        recs = load_benchmark_split(args.eval_file, dp=runner.dp, split_name=args.eval_split_name)
        sim_res, cov = runner.simulate_records(
            recs,
            num_runs=args.num_runs,
            base_seed=args.base_seed,
            config_overrides=ovr,
            allow_partial_items=args.allow_partial_items,
            mirror_red_col=args.mirror_red_col,
            latent_probe_sigma=args.latent_probe_sigma,
            cache_tag=args.eval_split_name,
        )
        out = evaluate_bundle_on_split(
            args.bundle,
            args.data_dir,
            recs,
            sim_res,
            split_name=args.eval_split_name,
            out_dir=args.out_dir,
        )
        out["coverage"] = cov
        hyb = out["reports"]["hybrid_sim_to_real_ensemble"]["overall"]
        phys = out["reports"]["pure_rust_sim_raw"]["overall"]
        print(
            f"[{args.eval_split_name}] PureSim Acc={phys['accuracy']:.4f} AUC={phys['roc_auc']:.4f} | "
            f"Hybrid Acc={hyb['accuracy']:.4f} AUC={hyb['roc_auc']:.4f} Brier={hyb['brier']:.4f} G5_CI={hyb['g5_winner_ci']:.4f}"
        )
        return 0

    if not args.train_file or not args.val_file:
        ap.error("Provide --train-file and --val-file (or --bundle and --eval-file)")

    tr_recs = load_benchmark_split(args.train_file, dp=runner.dp, split_name="train")
    seen_ids = {r.combat_id for r in tr_recs}
    for ef in args.extra_train_files:
        for r in load_benchmark_split(ef, dp=runner.dp, split_name="train_extra"):
            if r.combat_id not in seen_ids:
                seen_ids.add(r.combat_id)
                tr_recs.append(r)
    va_recs = load_benchmark_split(args.val_file, dp=runner.dp, split_name="val")
    assert_disjoint_splits({"train": tr_recs, "val": va_recs})

    # Mirror only single-recorder combats (dual-recorder gold combats have exact t=0 hexes!)
    tr_single = [r for r in tr_recs if "dual" not in r.capture_mode]
    tr_gold = [r for r in tr_recs if "dual" in r.capture_mode]
    tr_sim: dict[str, CombatSimResult] = {}
    if tr_single:
        s1, _ = runner.simulate_records(
            tr_single,
            num_runs=args.num_runs,
            base_seed=args.base_seed,
            config_overrides=ovr,
            allow_partial_items=args.allow_partial_items,
            mirror_red_col=args.mirror_red_col,
            latent_probe_sigma=args.latent_probe_sigma,
            cache_tag="train_single",
        )
        tr_sim.update(s1)
    if tr_gold:
        s2, _ = runner.simulate_records(
            tr_gold,
            num_runs=args.num_runs,
            base_seed=args.base_seed + 3333,
            config_overrides=ovr,
            allow_partial_items=args.allow_partial_items,
            mirror_red_col=False,
            latent_probe_sigma=args.latent_probe_sigma,
            cache_tag="train_gold",
        )
        tr_sim.update(s2)

    va_sim, _ = runner.simulate_records(
        va_recs,
        num_runs=args.num_runs,
        base_seed=args.base_seed + 7777,
        config_overrides=ovr,
        allow_partial_items=args.allow_partial_items,
        mirror_red_col=args.mirror_red_col,
        latent_probe_sigma=args.latent_probe_sigma,
        cache_tag="val",
    )
    summary = train_and_evaluate_calibrators(
        data_dir=args.data_dir,
        train_records=tr_recs,
        train_sim=tr_sim,
        val_records=va_recs,
        val_sim=va_sim,
        out_dir=args.out_dir,
        n_folds=args.n_folds,
        epochs=args.epochs,
        seed=args.base_seed,
    )
    for row in summary["val_leaderboard"]:
        print(
            f"  {row['model']:30s} Acc={row['accuracy']:.4f} AUC={row['roc_auc']:.4f} "
            f"Brier={row['brier']:.4f} LL={row['log_loss']:.4f} ECE={row['ece_10']:.4f} G5_CI={row['g5_winner_ci']:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
