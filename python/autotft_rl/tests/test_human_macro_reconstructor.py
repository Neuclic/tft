"""Unit tests for Top-4 human buy/sell/econ macro trajectory reconstructor."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT / "python", REPO_ROOT / "crates" / "tft-py" / "python"):
    _ps = str(_p)
    if _p.exists() and _ps not in sys.path:
        sys.path.insert(0, _ps)

from autotft_rl.human_macro_reconstructor import (
    ACTION_BUY_SHOP,
    ACTION_BUY_XP,
    ACTION_END_PREP,
    ACTION_REFRESH_SHOP,
    ACTION_SELL_SLOT,
    _is_action_legal,
    build_human_macro_dataset,
)

DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"


def test_reconstruct_buy_sell_reroll_xp_and_zero_illegal(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    raw_dir.mkdir()

    # Synthetic 1st-place Diamond game with BuyXp, SellSlot, BuyShop, RefreshShop, EndPrepPhase
    stages = [
        # Round 1-4 (initial board & bench)
        {
            "match_info": {"round_type": {"stage": "1-4", "type": "PVE"}},
            "me": {"gold": "10", "health": "100", "xp": {"level": 3, "current_xp": 2, "xp_max": 6}},
            "board": {
                "board_pieces": {
                    "cell_22": {"name": "DA_Garen19", "level": "1"},
                    "cell_23": {"name": "DA_Neeko19", "level": "1"},
                    "cell_1": {"name": "DA_Lux19", "level": "1"},
                }
            },
            "bench": {
                "bench_pieces": {
                    "cell_1": {"name": "DA_Lillia19", "level": "1"},
                    "cell_2": {"name": "DA_Braum19", "level": "1"},
                }
            },
            "shops": [],
        },
        # Round 2-1: buys 1x XP (+4 -> lvl 4), sells Lillia from bench, buys Ahri, rerolls, buys MissFortune
        {
            "match_info": {"round_type": {"stage": "2-1", "type": "PVP"}},
            "me": {"gold": "12", "health": "100", "xp": {"level": 4, "current_xp": 2, "xp_max": 10}},
            "board": {
                "board_pieces": {
                    "cell_22": {"name": "DA_Garen19", "level": "1"},
                    "cell_23": {"name": "DA_Neeko19", "level": "1"},
                    "cell_1": {"name": "DA_Lux19", "level": "1"},
                    "cell_7": {"name": "DA_Ahri19", "level": "1"},
                }
            },
            "bench": {
                "bench_pieces": {
                    "cell_2": {"name": "DA_Braum19", "level": "1"},
                    "cell_3": {"name": "DA_MissFortune19", "level": "1"},
                }
            },
            "shops": [
                {
                    "shop_pieces": {
                        "slot_1": {"name": "DA_Ahri19", "bought": True},
                        "slot_2": {"name": "DA_Garen19"},
                        "slot_3": {"name": "DA_Neeko19"},
                        "slot_4": {"name": "DA_Lux19"},
                        "slot_5": {"name": "DA_Braum19"},
                    }
                },
                {
                    "shop_pieces": {
                        "slot_1": {"name": "DA_Garen19"},
                        "slot_2": {"name": "DA_MissFortune19", "bought": True},
                        "slot_3": {"name": "DA_Neeko19"},
                        "slot_4": {"name": "DA_Lux19"},
                        "slot_5": {"name": "DA_Braum19"},
                    }
                },
            ],
            "roster": {
                "player_status": {
                    "TopPlayer": {"health": 100, "xp": 4, "rank": 0, "tag_line": "1111"},
                    "Opp1": {"health": 94, "xp": 4, "rank": 0, "tag_line": "2222"},
                }
            },
        },
    ]
    # Pad extra rounds so len(sd) >= 8 and terminal rank = 1
    for idx, sr in enumerate(("2-2", "2-3", "2-5", "3-1", "3-2", "4-2")):
        stages.append(
            {
                "match_info": {"round_type": {"stage": sr, "type": "PVP"}},
                "me": {"gold": "30", "health": "80", "xp": {"level": 6, "current_xp": 4, "xp_max": 36}},
                "board": stages[1]["board"],
                "bench": stages[1]["bench"],
                "shops": [stages[1]["shops"][0]],
                "roster": {
                    "player_status": {
                        "TopPlayer": {"health": 80, "xp": 6, "rank": 1 if idx == 5 else 0, "tag_line": "1111"},
                        "Opp1": {"health": 0 if idx == 5 else 40, "xp": 6, "rank": 2 if idx == 5 else 0, "tag_line": "2222"},
                    }
                },
            }
        )

    match_top1 = {
        "stage_data": json.dumps(stages),
        "set": "TFTSet19",
        "summoner_tier": "DIAMOND",
        "summoner_name": "TopPlayer",
        "tagline": "1111",
        "region": "TW2",
        "datetime": 2000,
        "portal": "TFT_Portals_Default_NoPortal",
    }
    # Also create an 8th-place match that MUST be filtered out when max_placement=4
    stages_8th = json.loads(json.dumps(stages))
    stages_8th[-1]["roster"]["player_status"]["TopPlayer"]["rank"] = 8
    match_8th = dict(match_top1, stage_data=json.dumps(stages_8th), summoner_name="EighthPlayer")
    stages_8th[-1]["roster"]["player_status"]["EighthPlayer"] = stages_8th[-1]["roster"]["player_status"].pop("TopPlayer")
    match_8th["stage_data"] = json.dumps(stages_8th)

    (raw_dir / "m_top1.json").write_text(json.dumps(match_top1), encoding="utf-8")
    (raw_dir / "m_8th.json").write_text(json.dumps(match_8th), encoding="utf-8")

    summary = build_human_macro_dataset(
        raw_dir,
        DATA_DIR,
        out_dir,
        val_fraction=0.0,
        max_placement=4,
        target_samples=1000,
        num_workers=1,
    )
    assert summary["matches_reconstructed"] == 1
    assert summary["total_samples"] > 0
    assert summary["action_counts"].get("BuyShop", 0) >= 2
    assert summary["action_counts"].get("RefreshShop", 0) >= 1
    assert summary["action_counts"].get("BuyXp", 0) >= 1
    assert summary["action_counts"].get("SellSlot", 0) >= 1
    assert summary["action_counts"].get("EndPrepPhase", 0) >= 1

    # Verify every single stored sample unpacks cleanly and is 100% mask-legal!
    data = np.load(summary["npz_path"])
    obs = data["obs_fp16"]
    masks = np.unpackbits(data["mask_packed"], axis=1)
    actions = data["actions"]
    assert obs.shape == (summary["total_samples"], 75, 32)
    assert masks.shape == (summary["total_samples"], 2040)
    assert np.isfinite(obs.astype(np.float32)).all()
    for i in range(len(actions)):
        act = (int(actions[i, 0]), int(actions[i, 1]), int(actions[i, 2]))
        assert _is_action_legal(masks[i].tolist(), act), f"Sample {i} action {act} is illegal!"
