"""Unit & Anti-Leakage Verification Tests for Macro-G5 Evaluation, SimConfig Opt, and Hybrid Calibrator."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import pytest
import torch

from autotft_flywheel.macro_g5_eval import (
    CombatGroundTruthOnly,
    CombatSimResult,
    DatapackAliasResolver,
    MacroCombatRecord,
    MacroSimRunner,
    SimUnitTelemetry,
    UnitBattleStatsTruth,
    UnitPlacementInput,
    assert_disjoint_splits,
    assert_no_forbidden_fields,
    build_matchup_file_from_precombat,
    compute_binary_classification_metrics,
    compute_roc_auc,
    evaluate_predictions,
    inspect_high_confidence_errors,
    run_residual_attribution,
)
from autotft_flywheel.position_ingest import load_datapack_context
from autotft_flywheel.residual_calibrator import (
    AntisymHistGBDT,
    AntisymLinearResidual,
    PhysicsGuidedNODE,
    PhysicsGuidedResNetMLP,
    PhysicsGuidedSetTransformer,
    PurePhysicsLatentCalibrator,
    _swap_board_tensor,
    _swap_physics_tensor,
    _swap_unit_tensors,
    build_entity_vocab,
    encode_records_leakage_free,
    evaluate_bundle_on_split,
    make_uuid_group_folds,
    train_and_evaluate_calibrators,
)
from autotft_flywheel.sim_param_opt import optimize_sim_config

S19_PACK = Path(r"E:\TFT\data\s19_19.1b")


def _make_synthetic_dataset(
    n_matches: int = 40,
    seed: int = 123,
) -> tuple[list[MacroCombatRecord], dict[str, CombatSimResult]]:
    """Creates deterministic synthetic combats with known champion drift (`TFT19_Ahri` under-rated in sim)."""
    rng = random.Random(seed)
    champs = ["TFT19_Garen", "TFT19_Braum", "TFT19_Ahri", "TFT19_Ashe", "TFT19_Jinx", "TFT19_Annie"]
    items = ["TFT_Item_WarmogsArmor", "TFT_Item_BlueBuff", "TFT_Item_Deathblade", "TFT_Item_BrambleVest"]

    records: list[MacroCombatRecord] = []
    sim_results: dict[str, CombatSimResult] = {}

    for i in range(n_matches):
        uuid = f"match-{i // 2:04d}"
        cid = f"{uuid}_3-{1 + (i % 5)}"
        b_c = rng.sample(champs, 3)
        r_c = rng.sample(champs, 3)

        b_units = [
            UnitPlacementInput(
                raw_name=c,
                champion_id=c,
                star=2 if j == 0 else 1,
                row=0 if j == 0 else 3,
                col=2 + j,
                raw_items=[items[j % len(items)]],
                mapped_items=[items[j % len(items)]],
            )
            for j, c in enumerate(b_c)
        ]
        r_units = [
            UnitPlacementInput(
                raw_name=c,
                champion_id=c,
                star=2 if j == 0 else 1,
                row=0 if j == 0 else 3,
                col=2 + j,
                raw_items=[items[(j + 1) % len(items)]],
                mapped_items=[items[(j + 1) % len(items)]],
            )
            for j, c in enumerate(r_c)
        ]

        # True logit = sim signal + strong positive bias for TFT19_Ahri (sim under-rates Ahri!)
        ahri_diff = (1.0 if "TFT19_Ahri" in b_c else 0.0) - (1.0 if "TFT19_Ahri" in r_c else 0.0)
        base_strength = rng.gauss(0.0, 1.4)
        p_sim = 1.0 / (1.0 + math.exp(-base_strength * 1.5))
        p_true = 1.0 / (1.0 + math.exp(-(base_strength + 2.2 * ahri_diff)))
        y_blue = 1.0 if rng.random() < p_true else 0.0
        winner = "Blue" if y_blue == 1.0 else "Red"

        # Synthetic per-unit battle_stats & sim telemetry (Ahri deals 0.35x damage in sim vs real)
        bs_units: list[UnitBattleStatsTruth] = []
        sim_tel: list[SimUnitTelemetry] = []
        uid_counter = 0
        for t_idx, (team_lbl, ulist) in enumerate([("Blue", b_units), ("Red", r_units)]):
            for u in ulist:
                real_dmg = 1800.0 if u.champion_id == "TFT19_Ahri" else 900.0
                sim_dmg = 600.0 if u.champion_id == "TFT19_Ahri" else 920.0
                bs_units.append(
                    UnitBattleStatsTruth(
                        team=t_idx,
                        raw_name=u.champion_id or u.raw_name,
                        champion_id=u.champion_id or u.raw_name,
                        phy_dmg=real_dmg * 0.2,
                        mag_dmg=real_dmg * 0.8,
                        true_dmg=0.0,
                        total_dmg=real_dmg,
                        total_blocked=300.0,
                        shielded=150.0,
                        healed=80.0,
                    )
                )
                sim_tel.append(
                    SimUnitTelemetry(
                        unit_id=uid_counter,
                        team=team_lbl,
                        champion_id=u.champion_id or u.raw_name,
                        star=u.star,
                        row=u.row,
                        col=u.col,
                        cast_rate=0.95,
                        first_cast_mean_sec=4.0,
                        casts_mean=2.0,
                        phy_dmg_mean=sim_dmg * 0.2,
                        mag_dmg_mean=sim_dmg * 0.8,
                        true_dmg_mean=0.0,
                        total_dmg_mean=sim_dmg,
                        damage_blocked_mean=310.0,
                        damage_taken_mean=1000.0,
                        shielding_done_mean=160.0,
                        healing_done_mean=75.0,
                        survival_rate=0.7 if (team_lbl == "Blue") == (p_sim > 0.5) else 0.2,
                        kills_mean=1.0,
                    )
                )
                uid_counter += 1

        rec = MacroCombatRecord(
            combat_id=cid,
            match_uuid=uuid,
            stage=2 + (i % 4),
            round_num=1 + (i % 5),
            stage_round=f"{2 + (i % 4)}-{1 + (i % 5)}",
            blue_units=b_units,
            red_units=r_units,
            ground_truth_only=CombatGroundTruthOnly(
                observed_winner=winner,
                y_blue=y_blue,
                reference_baseline_p_blue=p_true,
                blue_hp_loss=8.0 if winner == "Red" else None,
                red_hp_loss=8.0 if winner == "Blue" else None,
                battle_stats_units=bs_units,
            ),
        )
        records.append(rec)
        b_wins = int(round(p_sim * 100))
        sim_results[cid] = CombatSimResult(
            combat_id=cid,
            status="ok",
            num_runs=100,
            blue_wins=b_wins,
            red_wins=100 - b_wins,
            draws=0,
            blue_win_rate=b_wins / 100.0,
            red_win_rate=(100 - b_wins) / 100.0,
            draw_rate=0.0,
            duration={"mean": 14.0, "std": 2.0, "p05": 11.0, "p50": 14.0, "p95": 18.0},
            blue_survivors={"mean": 2.0 * p_sim, "std": 0.6, "p05": 0.0, "p50": 2.0 * p_sim, "p95": 3.0},
            red_survivors={"mean": 2.0 * (1.0 - p_sim), "std": 0.6, "p05": 0.0, "p50": 2.0 * (1.0 - p_sim), "p95": 3.0},
            blue_remaining_hp={"mean": 1500.0 * p_sim, "std": 300.0, "p05": 0.0, "p50": 1500.0 * p_sim, "p95": 2500.0},
            red_remaining_hp={"mean": 1500.0 * (1.0 - p_sim), "std": 300.0, "p05": 0.0, "p50": 1500.0 * (1.0 - p_sim), "p95": 2500.0},
            unit_telemetry=sim_tel,
            has_rich_telemetry=True,
        )

    return records, sim_results


# ---------------------------------------------------------------------------
# 1. Strict Anti-Leakage & Split Disjointness Tests
# ---------------------------------------------------------------------------


def test_anti_leakage_guards_and_mutation_invariance() -> None:
    dp = load_datapack_context(S19_PACK)
    resolver = DatapackAliasResolver(dp)
    records, sim_results = _make_synthetic_dataset(n_matches=24, seed=7)
    vocab = build_entity_vocab(records, dp, resolver, min_sparse_count=1)

    # Precombat view must pass strict forbidden-field assertion
    pre = records[0].to_precombat_view()
    assert_no_forbidden_fields(pre)

    # Injecting ANY forbidden post-combat / MetaTFT field must raise ValueError immediately
    for forbidden_key in (
        "battle_stats",
        "round_outcome",
        "local_player_damage",
        "damage_tracker",
        "winrate_info",
        "reference_baseline",
        "post_round_hp",
    ):
        corrupted = copy.deepcopy(pre)
        corrupted[forbidden_key] = {"secret": 0.99}
        with pytest.raises(ValueError, match="ANTI-LEAKAGE VIOLATION"):
            assert_no_forbidden_fields(corrupted)
        with pytest.raises(ValueError, match="ANTI-LEAKAGE VIOLATION"):
            build_matchup_file_from_precombat(corrupted, dp)

    # Mathematical ZERO-LEAKAGE proof: mutating ALL post-combat truth & MetaTFT reference_baseline
    # must leave every single input feature tensor BIT-IDENTICAL!
    ds_orig = encode_records_leakage_free(records, sim_results, dp, resolver, vocab)
    mutated = copy.deepcopy(records)
    for rec in mutated:
        rec.ground_truth_only.reference_baseline_p_blue = 0.9999
        rec.ground_truth_only.blue_hp_loss = 99.0
        rec.ground_truth_only.red_hp_loss = 99.0
        for u in rec.ground_truth_only.battle_stats_units:
            u.total_dmg = 999999.0
            u.shielded = 999999.0
    ds_mut = encode_records_leakage_free(mutated, sim_results, dp, resolver, vocab)

    np.testing.assert_array_equal(ds_orig.phys, ds_mut.phys)
    np.testing.assert_array_equal(ds_orig.board, ds_mut.board)
    np.testing.assert_array_equal(ds_orig.sparse, ds_mut.sparse)
    np.testing.assert_array_equal(ds_orig.unit_cont, ds_mut.unit_cont)
    np.testing.assert_array_equal(ds_orig.unit_champ_ids, ds_mut.unit_champ_ids)
    np.testing.assert_array_equal(ds_orig.unit_item_ids, ds_mut.unit_item_ids)


def test_disjoint_split_assertion_and_group_folds() -> None:
    records, _ = _make_synthetic_dataset(n_matches=20, seed=11)
    train_r = [r for r in records if int(r.match_uuid.split("-")[1]) < 6]
    val_r = [r for r in records if int(r.match_uuid.split("-")[1]) >= 6]
    counts = assert_disjoint_splits({"train": train_r, "val": val_r})
    assert counts["train"] == 6 and counts["val"] == 4

    # Overlap must fail loudly
    with pytest.raises(ValueError, match="SPLIT LEAKAGE VIOLATION"):
        assert_disjoint_splits({"train": train_r, "val": val_r + [train_r[0]]})

    # Group K-fold must keep every match_uuid in exactly 1 fold
    folds = make_uuid_group_folds([r.match_uuid for r in records], n_folds=5, seed=42)
    by_uuid: dict[str, set[int]] = {}
    for r, f in zip(records, folds):
        by_uuid.setdefault(r.match_uuid, set()).add(int(f))
    assert all(len(fs) == 1 for fs in by_uuid.values())


# ---------------------------------------------------------------------------
# 2. Exact Antisymmetry Invariance Tests
# ---------------------------------------------------------------------------


def test_all_models_are_exact_antisymmetric_under_team_swap() -> None:
    torch.manual_seed(0)
    dp = load_datapack_context(S19_PACK)
    resolver = DatapackAliasResolver(dp)
    records, sim_results = _make_synthetic_dataset(n_matches=12, seed=9)
    vocab = build_entity_vocab(records, dp, resolver, min_sparse_count=1)
    ds = encode_records_leakage_free(records, sim_results, dp, resolver, vocab)

    p = torch.from_numpy(ds.phys)
    b = torch.from_numpy(ds.board)
    s = torch.from_numpy(ds.sparse)
    uc = torch.from_numpy(ds.unit_champ_ids)
    ui = torch.from_numpy(ds.unit_item_ids)
    ur = torch.from_numpy(ds.unit_role_ids)
    ut = torch.from_numpy(ds.unit_team_sign)
    um = torch.from_numpy(ds.unit_mask)
    uco = torch.from_numpy(ds.unit_cont)
    bt = torch.from_numpy(ds.blue_trait_vec)
    rt = torch.from_numpy(ds.red_trait_vec)

    p_sw = _swap_physics_tensor(p)
    b_sw = _swap_board_tensor(b)
    uc_sw, ui_sw, ur_sw, ut_sw, um_sw, uco_sw = _swap_unit_tensors(uc, ui, ur, ut, um, uco)

    m_phys = PurePhysicsLatentCalibrator(p.shape[1]).eval()
    m_lin = AntisymLinearResidual(p.shape[1], b.shape[1], s.shape[1]).eval()
    m_mlp = PhysicsGuidedResNetMLP(p.shape[1], b.shape[1], s.shape[1]).eval()
    m_node = PhysicsGuidedNODE(p.shape[1], b.shape[1], s.shape[1], num_trees=8, depth=3).eval()
    m_tf = PhysicsGuidedSetTransformer(
        len(vocab.champ_to_idx),
        len(vocab.item_to_idx),
        bt.shape[1],
        p.shape[1],
        b.shape[1],
        d_model=32,
        n_heads=2,
        n_layers=1,
    ).eval()

    with torch.no_grad():
        assert torch.max(torch.abs(m_phys(p) + m_phys(p_sw))).item() < 1e-5
        assert torch.max(torch.abs(m_lin(p, b, s) + m_lin(p_sw, b_sw, -s))).item() < 1e-5
        assert torch.max(torch.abs(m_mlp(p, b, s) + m_mlp(p_sw, b_sw, -s))).item() < 1e-5
        assert torch.max(torch.abs(m_node(p, b, s) + m_node(p_sw, b_sw, -s))).item() < 1e-5
        out_fwd = m_tf(p, b, uc, ui, ur, ut, um, uco, bt, rt)
        out_rev = m_tf(p_sw, b_sw, uc_sw, ui_sw, ur_sw, ut_sw, um_sw, uco_sw, rt, bt)
        assert torch.max(torch.abs(out_fwd + out_rev)).item() < 1e-5

    # Exact antisymmetry for pure-NumPy HistGBDT as well
    gbdt = AntisymHistGBDT(p.shape[1], b.shape[1], n_estimators=10, max_depth=3, min_child_hess=1.0, seed=5)
    gbdt.fit(ds.phys, ds.board, ds.sparse, ds.y, ds.phys, ds.board, ds.sparse, ds.y)
    g_fwd = gbdt.predict_logits(ds.phys, ds.board, ds.sparse)
    g_rev = gbdt.predict_logits(p_sw.numpy(), b_sw.numpy(), -ds.sparse)
    assert float(np.max(np.abs(g_fwd + g_rev))) < 1e-6


# ---------------------------------------------------------------------------
# 3. Metrics, Residual Attribution & HC Error Inspector Tests
# ---------------------------------------------------------------------------


def test_metrics_residual_attribution_and_hc_inspector() -> None:
    dp = load_datapack_context(S19_PACK)
    records, sim_results = _make_synthetic_dataset(n_matches=160, seed=42)

    # Exact ROC-AUC sanity
    assert abs(compute_roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) - 0.75) < 1e-9
    assert abs(compute_roc_auc(np.array([0, 1]), np.array([0.5, 0.5])) - 0.5) < 1e-9

    preds = {cid: sr.blue_win_rate for cid, sr in sim_results.items()}
    report = evaluate_predictions(records, preds, sim_results=sim_results, dp=dp)
    assert report["overall"]["n"] == 160
    assert 0.0 <= report["overall"]["roc_auc"] <= 1.0
    assert report["metatft_comparison"]["matched_rows"] == 160
    assert report["battle_stats_alignment"]["combats_with_rich_battle_stats"] == 160

    # Residual attribution MUST flag TFT19_Ahri as top under-rated & under-damaging ticket
    attr = run_residual_attribution(
        records,
        sim_results,
        dp,
        min_entity_count=10,
        battle_stats_alignment=report["battle_stats_alignment"],
    )
    assert len(attr["top_tickets"]) >= 1
    top3_entities = [t["entity_id"] for t in attr["top_tickets"][:3]]
    assert any("TFT19_Ahri" in e for e in top3_entities), f"Expected Ahri in top3, got {top3_entities}"
    ahri_ticket = next(t for t in attr["top_tickets"] if "TFT19_Ahri" in t["entity_id"])
    assert ahri_ticket["ridge_coef"] > 0.0
    assert ahri_ticket["assignee"] == "@pack-sync"
    if ahri_ticket["entity_type"] == "champ":
        assert "UNDER-DAMAGING" in ahri_ticket["diagnosis"]

    # High-confidence error inspector must surface repros with unit telemetry diffs
    hc = inspect_high_confidence_errors(records, sim_results, dp, min_sim_error=0.65, max_metatft_error=0.45)
    assert isinstance(hc, list)
    if hc:
        assert "blue_board" in hc[0] and "top_unit_telemetry_diffs" in hc[0]


# ---------------------------------------------------------------------------
# 4. Real `tft_py` + `s19_19.1b` End-to-End Integration & Bundle Parity
# ---------------------------------------------------------------------------


def test_real_tft_py_runner_and_calibrator_bundle_parity(tmp_path: Path) -> None:
    records, _ = _make_synthetic_dataset(n_matches=48, seed=99)
    runner = MacroSimRunner(S19_PACK, cache_dir=tmp_path / "sim_cache")
    sim_res, cov = runner.simulate_records(
        records,
        num_runs=10,
        base_seed=1001,
        cache_tag="unit_test",
    )
    assert cov["simulated_ok"] == len(records)

    # Split cleanly by match_uuid
    train_r = [r for r in records if int(r.match_uuid.split("-")[1]) < 14]
    val_r = [r for r in records if 14 <= int(r.match_uuid.split("-")[1]) < 19]
    hold_r = [r for r in records if int(r.match_uuid.split("-")[1]) >= 19]
    assert_disjoint_splits({"train": train_r, "val": val_r, "holdout": hold_r})

    # Fast 2-fold CPU train -> save bundle -> reload and verify exact Holdout evaluation
    summary = train_and_evaluate_calibrators(
        data_dir=S19_PACK,
        train_records=train_r,
        train_sim=sim_res,
        val_records=val_r,
        val_sim=sim_res,
        out_dir=tmp_path / "cal_out",
        n_folds=2,
        epochs=3,
        batch_size=16,
        seed=42,
        include_board_only_ablation=True,
        device_str="cpu",
    )
    bundle_p = Path(summary["bundle_path"])
    assert bundle_p.is_file()

    hold_eval_1 = evaluate_bundle_on_split(
        bundle_p, S19_PACK, hold_r, sim_res, split_name="holdout", out_dir=tmp_path / "hold_out", device_str="cpu"
    )
    hold_eval_2 = evaluate_bundle_on_split(
        bundle_p, S19_PACK, hold_r, sim_res, split_name="holdout", device_str="cpu"
    )
    assert hold_eval_1["reports"]["hybrid_sim_to_real_ensemble"]["overall"]["brier"] == (
        hold_eval_2["reports"]["hybrid_sim_to_real_ensemble"]["overall"]["brier"]
    )
    assert (tmp_path / "hold_out" / "holdout_full_report.md").is_file()
