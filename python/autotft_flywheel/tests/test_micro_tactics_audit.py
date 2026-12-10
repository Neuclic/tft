"""Unit & integration tests for `autotft_flywheel.micro_tactics_audit` (Module D / G4-Micro)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from autotft_flywheel.micro_tactics_audit import (
    MicroTacticsMetadata,
    analyze_board_snapshot,
    audit_policy_micro_tactics,
    evaluate_head_to_head_league_lobby,
    export_comparative_spectator_replays,
)
from autotft_rl.bc_trainer import _first_legal_action
from autotft_rl.model import ACTION_END_PREP_PHASE, ACTION_MASK_LEN, MASK_ACTION_TYPE_OFFSET

DATA_DIR = Path(r"E:\TFT\data\s19_19.1b")


class _DummyLegalPolicy:
    """Minimal fast legal policy conforming to GpuEntityTransformerPolicy interface for unit testing."""

    def __init__(self, model_id: str, seed: int = 0) -> None:
        self.model_id = model_id
        self.param_count = 123_456
        self.device = torch.device("cpu")
        self._seed = seed

    def select_action_batch_tensors(
        self,
        obs_t: torch.Tensor,
        mask_t: torch.Tensor,
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> dict[str, torch.Tensor]:
        mask_np = mask_t.detach().cpu().numpy()
        n = mask_np.shape[0]
        acts = np.zeros((n, 3), dtype=np.int64)
        for i in range(n):
            m = mask_np[i]
            # Pick modal/orb if mandatory, else buy first shop slot if under cap, else EndPrep
            if m[MASK_ACTION_TYPE_OFFSET + 3] == 1:
                acts[i] = _first_legal_action(m)
            elif m[MASK_ACTION_TYPE_OFFSET + 8] == 1:
                acts[i] = _first_legal_action(m)
            elif m[MASK_ACTION_TYPE_OFFSET + ACTION_END_PREP_PHASE] == 1:
                acts[i] = (ACTION_END_PREP_PHASE, 0, 0)
            else:
                acts[i] = _first_legal_action(m)
        return {
            "actions": torch.from_numpy(acts),
            "log_probs": torch.zeros((n,), dtype=torch.float32),
            "values": torch.zeros((n,), dtype=torch.float32),
        }

    def select_action(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        *,
        deterministic: bool = True,
        verify_legal: bool = True,
    ) -> dict[str, object]:
        out = self.select_action_batch_tensors(
            torch.from_numpy(obs[None, ...]),
            torch.from_numpy(mask[None, ...]),
            deterministic=deterministic,
        )
        return {"action": tuple(int(x) for x in out["actions"][0].tolist()), "value": 0.0}


def test_micro_metadata_classifies_s19_items_and_mismatches() -> None:
    meta = MicroTacticsMetadata(DATA_DIR)
    assert len(meta.champions) >= 50
    assert len(meta.items) >= 50

    # Verify data-driven archetypes match expected TFT semantics without hardcoded IDs
    assert meta.items["TFT_Item_WarmogsArmor"].archetype == "PureTank"
    assert meta.items["TFT_Item_BrambleVest"].archetype == "PureTank"
    assert meta.items["TFT_Item_Deathblade"].archetype == "PureAD"
    assert meta.items["TFT_Item_RabadonsDeathcap"].archetype == "PureAP"

    # Find a Marksman and a Tank dynamically from S19 metadata
    marksman = next(c for c in meta.champions.values() if c.role == "Marksman" and not c.has_ap_spell)
    tank = next(c for c in meta.champions.values() if c.role == "Tank")
    caster = next(c for c in meta.champions.values() if c.role == "Caster" and not c.has_ad_spell)

    # Obvious mismatches detected
    assert meta.classify_item_mismatch("TFT_Item_WarmogsArmor", marksman.champion_id) == "tank_item_on_ranged"
    assert meta.classify_item_mismatch("TFT_Item_Deathblade", tank.champion_id) == "ad_item_on_tank_or_ap"
    assert meta.classify_item_mismatch("TFT_Item_RabadonsDeathcap", tank.champion_id) == "ap_item_on_tank_or_ad"
    assert meta.classify_item_mismatch("TFT_Item_RabadonsDeathcap", marksman.champion_id) == "ap_item_on_tank_or_ad"
    assert meta.classify_item_mismatch("TFT_Item_Deathblade", caster.champion_id) == "ad_item_on_tank_or_ap"

    # Good matches & ThiefsGloves / Components NOT flagged
    assert meta.classify_item_mismatch("TFT_Item_WarmogsArmor", tank.champion_id) is None
    assert meta.classify_item_mismatch("TFT_Item_Deathblade", marksman.champion_id) is None
    assert meta.classify_item_mismatch("TFT_Item_RabadonsDeathcap", caster.champion_id) is None
    assert meta.classify_item_mismatch("TFT_Item_ThiefsGloves", marksman.champion_id) is None
    assert meta.classify_item_mismatch("TFT_Item_BFSword", tank.champion_id) is None


def test_analyze_board_snapshot_detects_bad_vs_good_micro() -> None:
    meta = MicroTacticsMetadata(DATA_DIR)
    marksman = next(c for c in meta.champions.values() if c.role == "Marksman" and not c.has_ap_spell)
    tank = next(c for c in meta.champions.values() if c.role == "Tank")
    caster = next(c for c in meta.champions.values() if c.role == "Caster" and not c.has_ad_spell)

    # Bad board: Marksman in row 4 (local row 0 = frontline) with Warmog; Tank in row 7 (backline) with Deathblade; empty row 0 check
    bad_view = {
        "board": [
            {"champion_id": marksman.champion_id, "row": 5, "col": 3, "items": ["TFT_Item_WarmogsArmor"]},
            {"champion_id": tank.champion_id, "row": 7, "col": 0, "items": ["TFT_Item_Deathblade"]},
            {"champion_id": caster.champion_id, "row": 7, "col": 6, "items": []},
        ],
        "items": [{"item_id": "TFT_Item_RabadonsDeathcap"}],
    }
    bad = analyze_board_snapshot(bad_view, meta)
    assert bad["completed_items"] == 2
    assert bad["mismatch_count"] == 2
    assert bad["ranged_front"] == 1
    assert bad["tank_backline"] == 1
    assert bad["empty_frontline"] is True
    assert bad["unequipped_completed"] == 1

    # Clean board: Tank in local row 0 with 3 tank items, Marksman in local row 3 with 3 AD items
    good_view = {
        "board": [
            {
                "champion_id": tank.champion_id,
                "row": 4,
                "col": 3,
                "items": ["TFT_Item_WarmogsArmor", "TFT_Item_BrambleVest", "TFT_Item_DragonsClaw"],
            },
            {
                "champion_id": marksman.champion_id,
                "row": 7,
                "col": 0,
                "items": ["TFT_Item_Deathblade", "TFT_Item_InfinityEdge", "TFT_Item_LastWhisper"],
            },
            {"champion_id": caster.champion_id, "row": 7, "col": 6, "items": []},
        ],
        "items": [],
    }
    good = analyze_board_snapshot(good_view, meta)
    assert good["completed_items"] == 6
    assert good["mismatch_count"] == 0
    assert good["ranged_front"] == 0
    assert good["tank_backline"] == 0
    assert good["empty_frontline"] is False
    assert good["primary_carry_items"] == 3
    assert good["primary_tank_items"] == 3


def test_audit_h2h_and_spectator_export_smoke(tmp_path: Path) -> None:
    pol_a = _DummyLegalPolicy("dummy_A", seed=1)
    pol_b = _DummyLegalPolicy("dummy_B", seed=2)

    # 1. G4-Micro Audit smoke
    rep = audit_policy_micro_tactics(
        pol_a,
        DATA_DIR,
        num_games=2,
        base_seed=910_000,
        batch_size=2,
        crn_sample_frames=2,
        crn_seeds_per_opponent=4,
        crn_max_candidates=8,
        crn_time_budget_ms=100,
    )
    assert rep["audit_type"] == "G4-Micro"
    assert rep["macro"]["num_games"] == 2
    assert rep["macro"]["illegal_actions"] == 0
    assert "obvious_mismatch_rate" in rep["itemization"]
    assert "ranged_frontline_rate" in rep["formation"]
    assert "mean_wr_regret" in rep["crn_regret"]

    # 2. Head-to-head 1+3+4 lobby smoke (2 seat-swapped games)
    h2h = evaluate_head_to_head_league_lobby(
        pol_a,
        pol_b,
        DATA_DIR,
        num_games=2,
        base_seed=920_000,
        batch_size=2,
        max_prep_steps=8,
    )
    assert h2h["num_games"] == 2
    assert h2h["seat_swapped_balanced"] is True
    assert h2h["illegal_actions_by_model"] == {}
    assert "mean_lp_delta" in h2h["paired_delta"]

    # 3. Comparative spectator & web-replay export smoke
    spec_dir = tmp_path / "spectator"
    wr_dir = tmp_path / "web_replay"
    exp = export_comparative_spectator_replays(
        pol_a,
        pol_b,
        DATA_DIR,
        seeds=(930_001,),
        spectator_out_dir=spec_dir,
        web_replay_out_dir=wr_dir,
    )
    assert exp["matches_exported"] == 1
    assert Path(exp["bundle_json_path"]).is_file()
    assert Path(exp["viewer_html_path"]).is_file()
    bundle = json.loads(Path(exp["bundle_json_path"]).read_text(encoding="utf-8"))
    assert len(bundle["matches"]) == 1
    assert len(bundle["matches"][0]["left"]["rounds"]) >= 1
