"""Unit tests for Diamond+ human peer board corpus builder (`autotft_rl.human_peer_pool`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT / "python", REPO_ROOT / "crates" / "tft-py" / "python"):
    _ps = str(_p)
    if _p.exists() and _ps not in sys.path:
        sys.path.insert(0, _ps)

from autotft_rl.human_peer_pool import (
    _extract_board_snapshot,
    _load_pack_tables,
    _resolve_champion_id,
    _resolve_item_id,
    build_diamond_plus_peer_pools,
    cell_to_local_slot,
)

DATA_DIR = REPO_ROOT / "data" / "s19_19.1b"


def test_cell_to_local_slot_orientation() -> None:
    # cell_22..28 = frontline A (local_row = 0), cell_1..7 = backline D (local_row = 3)
    assert cell_to_local_slot("cell_22") == 0   # row 0, col 0
    assert cell_to_local_slot("cell_28") == 6   # row 0, col 6
    assert cell_to_local_slot("cell_1") == 21   # row 3, col 0
    assert cell_to_local_slot("cell_7") == 27   # row 3, col 6
    assert cell_to_local_slot("cell_0") is None
    assert cell_to_local_slot("cell_29") is None


def test_champion_item_mapping_and_summon_filter() -> None:
    tables = _load_pack_tables(DATA_DIR)

    # Exact mappings & aliases
    cid, kind = _resolve_champion_id("DA_Ahri19", 3, 4, set(), tables)
    assert cid == "TFT19_Ahri" and kind == "exact"
    cid, kind = _resolve_champion_id("DA_Akali_TrueDamage19", 1, 5, set(), tables)
    assert cid == "TFT19_AkaliTD" and kind == "exact"

    # Summons & dummies skipped cleanly
    for summon in ("DA_3StarPyke_InfernalIdol", "DA_TrainingDummy", "DA_OceanSong19_Bongos", "DA_VoidSpawn"):
        cid, kind = _resolve_champion_id(summon, 0, 4, set(), tables)
        assert cid is None and kind == "skip_summon"

    # Proxy avoids colliding with existing board champions
    cid1, kind1 = _resolve_champion_id("DA_Galio19", 0, 4, set(), tables)
    assert cid1 == "TFT19_Braum" and kind1 == "proxy"
    cid2, kind2 = _resolve_champion_id("DA_Galio19", 0, 4, {"TFT19_Braum"}, tables)
    assert cid2 == "TFT19_Alistar" and kind2 == "proxy"

    # Modern renamed items & emblems map cleanly into s19_19.1b
    assert _resolve_item_id("DA_SpiritVisage", tables) == "TFT_Item_Redemption"
    assert _resolve_item_id("DA_VoidStaff", tables) == "TFT_Item_StatikkShiv"
    assert _resolve_item_id("DA_StrikersFlail", tables) == "TFT_Item_Guardbreaker"
    assert _resolve_item_id("DA_KrakensFury", tables) == "TFT_Item_RunaansHurricane"
    assert _resolve_item_id("DA_KDA19_Emblem", tables) == "TFT19_Item_KDAEmblemItem"


def test_build_diamond_plus_peer_pools_filters_tiers(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    raw_dir.mkdir()

    def _make_match(tier: str, set_name: str = "TFTSet19") -> dict:
        stages = []
        for sr in ("2-1", "2-2", "2-3", "2-5", "3-1", "3-2", "4-2"):
            stages.append(
                {
                    "match_info": {"round_type": {"stage": sr, "type": "PVP"}},
                    "me": {"gold": "30", "xp": {"level": 7}},
                    "board": {
                        "board_pieces": {
                            "cell_22": {"name": "DA_Neeko19", "level": "2", "item_1": "DA_SpiritVisage"},
                            "cell_23": {"name": "DA_Galio19", "level": "2", "item_1": "DA_WarmogsArmor"},
                            "cell_24": {"name": "DA_Garen19", "level": "2"},
                            "cell_1": {"name": "DA_Ahri19", "level": "2", "item_1": "DA_SpearOfShojin"},
                            "cell_7": {"name": "DA_MissFortune19", "level": "2", "item_1": "DA_InfinityEdge"},
                            "cell_25": {"name": "DA_TrainingDummy", "level": "1"},
                        },
                        "opponent_board_pieces": {
                            "cell_22": {"name": "DA_Braum19", "level": "2"},
                            "cell_23": {"name": "DA_Taric19", "level": "2"},
                            "cell_24": {"name": "DA_Illaoi19", "level": "2"},
                            "cell_1": {"name": "DA_Lux19", "level": "2"},
                            "cell_7": {"name": "DA_Jinx19", "level": "2"},
                        },
                    },
                }
            )
        return {"stage_data": json.dumps(stages), "set": set_name, "summoner_tier": tier}

    (raw_dir / "d1.json").write_text(json.dumps(_make_match("DIAMOND")), encoding="utf-8")
    (raw_dir / "m1.json").write_text(json.dumps(_make_match("MASTER")), encoding="utf-8")
    (raw_dir / "e1.json").write_text(json.dumps(_make_match("EMERALD")), encoding="utf-8")
    (raw_dir / "p1.json").write_text(json.dumps(_make_match("PLATINUM")), encoding="utf-8")

    summary = build_diamond_plus_peer_pools(
        raw_dir, DATA_DIR, out_dir, val_fraction=0.0, min_traj_rounds=6, num_workers=1
    )
    assert summary["train_trajectories"] == 2
    assert summary["tier_counts"]["DIAMOND"] == 1
    assert summary["tier_counts"]["MASTER"] == 1
    assert summary["units_summon_skipped"] == 14  # 7 rounds * 2 Diamond+ matches


def test_emerald_from_dplus_players_bench_and_portal(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    state_dir = tmp_path / "state"
    out_dir = tmp_path / "out"
    raw_dir.mkdir()
    state_dir.mkdir()

    # Player A is currently MASTER in players.json -> their EMERALD replay MUST be included.
    (state_dir / "players.json").write_text(
        json.dumps(
            {
                "tw2|ClimberA#1111": {
                    "riot_id": "ClimberA#1111",
                    "region": "tw2",
                    "rating": "MASTER I 150 LP",
                },
                "tw2|StayEmerald#2222": {
                    "riot_id": "StayEmerald#2222",
                    "region": "tw2",
                    "rating": "EMERALD II 40 LP",
                },
            }
        ),
        encoding="utf-8",
    )

    def _make_match(
        tier: str,
        name: str,
        tag: str,
        dt: int,
        portal: str = "TFT_Portals_Default_NoPortal",
    ) -> dict:
        stages = []
        for sr in ("2-1", "2-2", "2-3", "2-5", "3-1", "3-2", "4-2"):
            stages.append(
                {
                    "match_info": {"round_type": {"stage": sr, "type": "PVP"}},
                    "me": {"gold": "42", "xp": {"level": 7}},
                    "board": {
                        "board_pieces": {
                            "cell_22": {"name": "DA_Galio19", "level": "2", "item_1": "DA_WarmogsArmor"},
                            "cell_23": {"name": "DA_Neeko19", "level": "2"},
                            "cell_24": {"name": "DA_Garen19", "level": "2"},
                            "cell_1": {"name": "DA_Ahri19", "level": "2"},
                            "cell_7": {"name": "DA_MissFortune19", "level": "2"},
                        },
                    },
                    "bench": {
                        "bench_pieces": {
                            "cell_1": {"name": "DA_Galio19", "level": "1", "items": []},
                            "cell_9": {"name": "DA_Ahri19", "level": "1", "items": ["DA_SpearOfShojin"]},
                            "cell_5": {"name": "DA_TrainingDummy", "level": "1", "items": []},
                        }
                    },
                }
            )
        return {
            "stage_data": json.dumps(stages),
            "set": "TFTSet19",
            "summoner_tier": tier,
            "summoner_name": name,
            "tagline": tag,
            "region": "TW2",
            "datetime": dt,
            "portal": portal,
        }

    # ClimberA EMERALD match (included via players.json)
    (raw_dir / "em_climber_a.json").write_text(
        json.dumps(_make_match("EMERALD", "ClimberA", "1111", 1000, "TFT_Portals_ScuttlePuddle")),
        encoding="utf-8",
    )
    # ClimberB EMERALD earlier match + DIAMOND later match (both included via latest raw tier)
    (raw_dir / "em_climber_b.json").write_text(
        json.dumps(_make_match("EMERALD", "ClimberB", "3333", 1000)),
        encoding="utf-8",
    )
    (raw_dir / "dia_climber_b.json").write_text(
        json.dumps(_make_match("DIAMOND", "ClimberB", "3333", 2000)),
        encoding="utf-8",
    )
    # StayEmerald EMERALD match (excluded)
    (raw_dir / "em_stay.json").write_text(
        json.dumps(_make_match("EMERALD", "StayEmerald", "2222", 1000)),
        encoding="utf-8",
    )

    summary = build_diamond_plus_peer_pools(
        raw_dir,
        DATA_DIR,
        out_dir,
        state_dir=state_dir,
        include_emerald_from_dplus_players=True,
        val_fraction=0.0,
        min_traj_rounds=6,
        num_workers=1,
    )
    assert summary["train_trajectories"] == 3
    assert summary["tier_counts"]["DIAMOND"] == 1
    assert summary["tier_counts"]["EMERALD_DPLUS"] == 2
    assert summary["bench_units_mapped"] == 3 * 7 * 2  # 2 real bench units per round (dummy skipped)
    assert summary["rounds_with_bench"] == 21

    pool = json.loads((out_dir / "diamond_plus_peer_train_pool.json").read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in pool["trajectories"]}
    assert by_id["em_climber_a"]["portal"] == "TFT_Portals_ScuttlePuddle"
    snap = by_id["em_climber_a"]["rounds"]["4-2"]
    assert "bench" in snap and len(snap["bench"]) == 2
    # Bench slots 0 (cell_1) and 8 (cell_9)
    assert [u[2] for u in snap["bench"]] == [0, 8]
    # Duplicate proxy DA_Galio19 on board (slot 0) and bench (slot 0) must share the exact same champion idx!
    board_galio_idx = [u[0] for u in snap["units"] if u[2] == 0][0]
    bench_galio_idx = [u[0] for u in snap["bench"] if u[2] == 0][0]
    assert board_galio_idx == bench_galio_idx


def test_s19_live_native_da_mapping_zero_proxy() -> None:
    live_dir = REPO_ROOT / "data" / "s19_live"
    if not live_dir.is_dir():
        return
    tables = _load_pack_tables(live_dir)

    for raw_c, expected in (
        ("DA_Galio19", "DA_Galio19"),
        ("DA_BaronNashor19", "DA_BaronNashor19"),
        ("DA_Seraphine19_Indie", "DA_SeraphineIndie19"),
        ("DA_Sona19_KDA", "DA_Sona19_KDA"),
        ("DA_18_Rakan", "DA_Rakan19"),
    ):
        cid, kind = _resolve_champion_id(raw_c, 0, 5, set(), tables)
        assert cid == expected and kind == "exact", f"{raw_c} -> {(cid, kind)}"

    for summon in (
        "DA_TrainingDummy",
        "DA_Golem",
        "DA_OceanSong19_Bongos",
        "DA_BaronNashor19_GrantBanjo",
        "Sold",
    ):
        cid, kind = _resolve_champion_id(summon, 0, 5, set(), tables)
        assert cid is None and kind == "skip_summon", f"{summon} -> {(cid, kind)}"

    for raw_i, expected_i in (
        ("DA_SpiritVisage", "DA_SpiritVisage"),
        ("DA_StrikersFlail", "DA_StrikersFlail"),
        ("DA_KrakensFury", "DA_KrakensFury"),
        ("DA_TacticiansCrown", "DA_TacticiansCrown"),
        ("TFT_Item_Deathblade", "DA_Deathblade"),
    ):
        assert _resolve_item_id(raw_i, tables) == expected_i


