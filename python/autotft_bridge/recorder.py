"""Structured Trajectory & Combat Ground-Truth Collector (`PLAN_v3.0.md` §8, §9.2, §11 M3).

Strictly consumes Player-View visual observations (`PlayerViewObservation`,
`CombatFrameObservation`) and executed GUI action results:

1. Writes per-game structured JSONL trajectories (`trajectories/game_XXXX.jsonl`)
   with Player-View observations, GUI actions, readback latencies, scouted opponent
   snapshots, carousel telemetry, and final placement.
2. Reconstructs canonical `tft-schema::MatchupFile` JSON from opening visual combat
   frames (`AnchoredVisionParser.parse_combat_frame`), tracks observed winner,
   surviving non-summon counts, remaining HP, combat duration, and per-unit
   `first_cast_sec`, and builds `tft-schema::ReplayRecording` Track B replays
   compatible with `tools/web-replay/index.html`.
3. Persists individual `combat_truth/combat_XXXX.json` files and an aggregated
   `combat_truth_corpus.json` consumed by `autotft_flywheel` (G5 Reality Alignment Gate).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .contracts import (
    BLUE_ROW_OFFSET,
    BOARD_COLS,
    ActionExecutionResult,
    BoardUnitView,
    CombatFrameObservation,
    OpponentScoutView,
    PlayerViewObservation,
    WinnerName,
)
from .virtual_client import S19GameData, load_s19_game_data

_SQRT3_OVER_2 = 0.866_025_4


def _tile_center_xy(row: int, col: int) -> tuple[float, float]:
    x = float(col) + (0.5 if (row & 1) else 0.0)
    y = float(row) * _SQRT3_OVER_2
    return (round(x, 4), round(y, 4))


def _compact_observation_dict(obs: PlayerViewObservation) -> dict[str, Any]:
    """Serialize `PlayerViewObservation` concisely for fast JSONL trajectory logging."""
    return {
        "phase": obs.phase,
        "stage_round": obs.stage_round,
        "stage": obs.stage,
        "round_num": obs.round_num,
        "prep_remaining_sec": round(obs.prep_remaining_sec, 2),
        "gold": obs.gold,
        "level": obs.level,
        "xp_to_next": obs.xp_to_next,
        "streak": obs.streak,
        "hp": obs.hp,
        "free_rerolls": obs.free_rerolls,
        "shop_locked": obs.shop_locked,
        "viewed_seat": obs.viewed_seat,
        "candidate_opponents_mask": obs.candidate_opponents_mask,
        "augments": list(obs.augments),
        "active_traits": dict(obs.active_traits),
        "board_count": len(obs.board),
        "bench_count": len(obs.bench),
        "item_count": len(obs.items),
        "orb_count": len(obs.loot_orbs),
        "modal_count": len(obs.modal_choices),
        "board": [
            {
                "uid": u.unit_id,
                "cid": u.champion_id,
                "star": u.star,
                "row": u.row,
                "col": u.col,
                "items": list(u.items),
            }
            for u in obs.board
        ],
        "bench": [
            {
                "uid": u.unit_id,
                "cid": u.champion_id,
                "star": u.star,
                "slot": u.col,
                "items": list(u.items),
            }
            for u in obs.bench
        ],
        "items": [{"slot": it.slot, "id": it.item_id} for it in obs.items],
        "shop": [
            {"slot": s.slot, "cid": s.champion_id, "cost": s.cost, "bought": s.purchased}
            for s in obs.shop
        ],
        "placement_if_done": obs.placement_if_done,
        "frame_seq": obs.frame_seq,
    }


class GameTrajectoryWriter:
    """Writes one game's structured JSONL trajectory (`trajectories/game_XXXX.jsonl`)."""

    def __init__(self, path: Path, game_id: int, seed: int) -> None:
        self.path = path
        self.game_id = game_id
        self.seed = seed
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("w", encoding="utf-8")
        self._step_idx = 0

    def _write_record(self, payload: dict[str, Any]) -> None:
        self._fp.write(json.dumps(payload, separators=(",", ":")) + "\n")

    def log_prep_step(
        self,
        obs: PlayerViewObservation,
        exec_result: ActionExecutionResult,
        audit_mismatches: list[str] | None = None,
    ) -> None:
        self._step_idx += 1
        self._write_record(
            {
                "record_type": "prep_step",
                "game_id": self.game_id,
                "step_idx": self._step_idx,
                "stage_round": obs.stage_round,
                "observation": _compact_observation_dict(obs),
                "execution": exec_result.to_dict(),
                "audit_mismatches": list(audit_mismatches or []),
            }
        )

    def log_scout_snapshot(
        self,
        stage_round: str,
        opponents: dict[int, OpponentScoutView],
        candidate_mask: int,
        elapsed_ms: float,
        returned_home: bool,
        retries: int,
    ) -> None:
        self._write_record(
            {
                "record_type": "auto_scout",
                "game_id": self.game_id,
                "stage_round": stage_round,
                "candidate_opponents_mask": candidate_mask,
                "opponents_scouted": sum(1 for o in opponents.values() if o.alive),
                "elapsed_ms": round(elapsed_ms, 3),
                "returned_home": returned_home,
                "retries": retries,
                "opponents": {
                    str(seat): {
                        "hp": o.hp,
                        "alive": o.alive,
                        "level": o.level,
                        "gold_tier": o.gold_tier,
                        "augments": list(o.augments),
                        "active_traits": dict(o.active_traits),
                        "is_candidate": o.is_candidate_opponent,
                        "unit_count": len(o.units),
                    }
                    for seat, o in sorted(opponents.items())
                },
            }
        )

    def log_carousel(
        self,
        stage_round: str,
        steps: int,
        retarget_count: int,
        retarget_latencies_ms: list[float],
        target_champion_id: str | None,
        target_item_id: str | None,
    ) -> None:
        self._write_record(
            {
                "record_type": "carousel",
                "game_id": self.game_id,
                "stage_round": stage_round,
                "steps": steps,
                "retarget_count": retarget_count,
                "retarget_latencies_ms": [round(x, 3) for x in retarget_latencies_ms],
                "target_champion_id": target_champion_id,
                "target_item_id": target_item_id,
            }
        )

    def log_combat_summary(self, truth_record: dict[str, Any]) -> None:
        obs = truth_record["observed"]
        self._write_record(
            {
                "record_type": "combat",
                "game_id": self.game_id,
                "combat_id": truth_record["combat_id"],
                "stage_round": truth_record["stage_round"],
                "seed": truth_record["seed"],
                "winner": obs["winner"],
                "duration_sec": obs["duration_sec"],
                "surviving_non_summon_count": obs["surviving_non_summon_count"],
                "blue_remaining_hp": obs["blue_remaining_hp"],
                "red_remaining_hp": obs["red_remaining_hp"],
                "first_cast_count": len(obs["unit_first_casts"]),
            }
        )

    def log_game_end(
        self,
        placement: int,
        rounds_played: int,
        combats_recorded: int,
        desync_count: int,
        elapsed_sec: float,
    ) -> None:
        self._write_record(
            {
                "record_type": "game_end",
                "game_id": self.game_id,
                "seed": self.seed,
                "placement": placement,
                "rounds_played": rounds_played,
                "combats_recorded": combats_recorded,
                "desync_count": desync_count,
                "elapsed_sec": round(elapsed_sec, 4),
            }
        )

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()


class CombatTruthCollector:
    """Reconstructs canonical `matchup.json`, observed truth, and Track B replays from pixels."""

    def __init__(
        self,
        out_dir: str | Path,
        data_dir: str | Path | None = None,
        combat_id_prefix: str = "combat",
    ) -> None:
        self.out_dir = Path(out_dir)
        self.combat_dir = self.out_dir / "combat_truth"
        self.combat_dir.mkdir(parents=True, exist_ok=True)
        self.data: S19GameData = load_s19_game_data(data_dir)
        self.combat_id_prefix = combat_id_prefix
        self._combat_seq = 0
        self.records_summary: list[dict[str, Any]] = []
        self.written_paths: list[Path] = []
        self.best_stage4_sample: dict[str, Any] | None = None

    def _infer_opponent_augments(
        self,
        opening_red_units: list[BoardUnitView],
        pre_combat_obs: PlayerViewObservation,
        combat_opening_obs: PlayerViewObservation | None,
        scouted_opponents: dict[int, OpponentScoutView] | None,
    ) -> tuple[int | None, list[str]]:
        """Identify active combat opponent seat & public augments strictly from Player-View."""
        opps_by_seat: dict[int, OpponentScoutView] = {
            o.seat_idx: o for o in pre_combat_obs.opponents
        }
        if scouted_opponents:
            for seat_idx, sc in scouted_opponents.items():
                opps_by_seat[seat_idx] = sc

        # 1. If combat HUD candidate mask marks the single active opponent seat (like live TFT swords icon)
        if combat_opening_obs is not None:
            cmask = combat_opening_obs.candidate_opponents_mask
            bits = [s for s in range(1, 8) if (cmask >> s) & 1]
            if len(bits) == 1:
                seat = bits[0]
                # Prefer rail augments from the live combat frame itself, falling back to scouted snapshot
                for o in combat_opening_obs.opponents:
                    if o.seat_idx == seat:
                        return seat, list(o.augments)
                if seat in opps_by_seat:
                    return seat, list(opps_by_seat[seat].augments)

        # 2. Match Red's opening visual roster multiset against scouted opponents
        red_sig = sorted((u.champion_id, u.star, tuple(sorted(u.items))) for u in opening_red_units)
        best_seat: int | None = None
        best_score = -1
        for seat, o in opps_by_seat.items():
            if not o.alive:
                continue
            opp_sig = sorted((u.champion_id, u.star, tuple(sorted(u.items))) for u in o.units)
            if opp_sig == red_sig:
                bonus = 10 if o.is_candidate_opponent else 0
                if 100 + bonus > best_score:
                    best_score = 100 + bonus
                    best_seat = seat
            else:
                # Overlap score fallback
                opp_champs = {u.champion_id for u in o.units}
                red_champs = {u.champion_id for u in opening_red_units}
                overlap = len(opp_champs & red_champs) * 2 + (5 if o.is_candidate_opponent else 0)
                if overlap > best_score:
                    best_score = overlap
                    best_seat = seat

        if best_seat is not None and best_seat in opps_by_seat:
            return best_seat, list(opps_by_seat[best_seat].augments)
        return None, []

    def _sanitize_items_for_schema(self, items: list[str]) -> list[str]:
        clean: list[str] = []
        seen_unique: set[str] = set()
        for iid in items:
            if iid not in self.data.items:
                continue
            if iid in self.data.unique_items:
                if iid in seen_unique:
                    continue
                seen_unique.add(iid)
            clean.append(iid)
            if len(clean) >= 3:
                break
        return clean

    def build_combat_truth_record(
        self,
        game_id: int,
        stage_round: str,
        stage: int,
        seed: int,
        pre_combat_obs: PlayerViewObservation,
        combat_frames: list[CombatFrameObservation],
        combat_opening_obs: PlayerViewObservation | None = None,
        scouted_opponents: dict[int, OpponentScoutView] | None = None,
    ) -> dict[str, Any] | None:
        """Build a full G5 combat ground-truth record + Track B ReplayRecording from visual frames."""
        clean_frames = [f for f in combat_frames if not f.occluded]
        if not clean_frames:
            return None

        opening = clean_frames[0]
        blue_open = [u for u in opening.units if u.alive and (u.team == "Blue" or u.row >= BLUE_ROW_OFFSET)]
        red_open = [u for u in opening.units if u.alive and (u.team == "Red" and u.row < BLUE_ROW_OFFSET)]

        if not blue_open or not red_open:
            return None

        # Deterministic ordering matching SeasonCompiler unit_id assignment (Blue 0..B-1, Red B..B+R-1)
        blue_open.sort(key=lambda u: (u.unit_id, u.row - BLUE_ROW_OFFSET, u.col))
        red_open.sort(key=lambda u: (u.unit_id, 3 - u.row, (BOARD_COLS - 1) - u.col))

        visual_to_canonical: dict[int, int] = {}
        canonical_meta: list[dict[str, Any]] = []
        blue_placements: list[dict[str, Any]] = []
        red_placements: list[dict[str, Any]] = []

        # Deduplicate local tiles defensively (should already be unique)
        used_blue_local: set[tuple[int, int]] = set()
        for u in blue_open:
            lr = max(0, min(3, u.row - BLUE_ROW_OFFSET))
            lc = max(0, min(BOARD_COLS - 1, u.col))
            if (lr, lc) in used_blue_local:
                continue
            used_blue_local.add((lr, lc))
            cid_idx = len(canonical_meta)
            visual_to_canonical[u.unit_id] = cid_idx
            items_clean = self._sanitize_items_for_schema(u.items)
            ch = self.data.champions[u.champion_id]
            star = max(1, min(3, u.star))
            blue_placements.append(
                {
                    "champion_id": u.champion_id,
                    "star": star,
                    "row": lr,
                    "col": lc,
                    "items": items_clean,
                    "permanent_stacks": int(u.permanent_stacks),
                    "is_player_local_coords": True,
                }
            )
            canonical_meta.append(
                {
                    "unit_id": cid_idx,
                    "uid": 1001 + cid_idx,
                    "team": "Blue",
                    "champion_id": u.champion_id,
                    "name": str(ch.get("name", u.champion_id)),
                    "star": star,
                    "role": str(ch.get("role", "Fighter")),
                    "traits": list(ch.get("traits", [])),
                    "items": items_clean,
                    "max_mana": float(ch["stats"]["max_mana"]),
                    "range_hex": int(ch["stats"]["range_hex"]),
                    "_base_hp": float(ch["stats"]["hp"][star - 1]),
                }
            )

        used_red_local: set[tuple[int, int]] = set()
        for u in red_open:
            lr = max(0, min(3, 3 - u.row))
            lc = max(0, min(BOARD_COLS - 1, (BOARD_COLS - 1) - u.col))
            if (lr, lc) in used_red_local:
                continue
            used_red_local.add((lr, lc))
            cid_idx = len(canonical_meta)
            visual_to_canonical[u.unit_id] = cid_idx
            items_clean = self._sanitize_items_for_schema(u.items)
            ch = self.data.champions[u.champion_id]
            star = max(1, min(3, u.star))
            red_placements.append(
                {
                    "champion_id": u.champion_id,
                    "star": star,
                    "row": lr,
                    "col": lc,
                    "items": items_clean,
                    "permanent_stacks": int(u.permanent_stacks),
                    "is_player_local_coords": True,
                }
            )
            canonical_meta.append(
                {
                    "unit_id": cid_idx,
                    "uid": 2001 + cid_idx,
                    "team": "Red",
                    "champion_id": u.champion_id,
                    "name": str(ch.get("name", u.champion_id)),
                    "star": star,
                    "role": str(ch.get("role", "Fighter")),
                    "traits": list(ch.get("traits", [])),
                    "items": items_clean,
                    "max_mana": float(ch["stats"]["max_mana"]),
                    "range_hex": int(ch["stats"]["range_hex"]),
                    "_base_hp": float(ch["stats"]["hp"][star - 1]),
                }
            )

        if not blue_placements or not red_placements:
            return None

        blue_augments = [
            a
            for a in (combat_opening_obs.augments if combat_opening_obs is not None else pre_combat_obs.augments)
            if a in self.data.augments
        ]
        opp_seat, raw_red_augs = self._infer_opponent_augments(
            red_open, pre_combat_obs, combat_opening_obs, scouted_opponents
        )
        red_augments = [a for a in raw_red_augs if a in self.data.augments]

        self._combat_seq += 1
        combat_id = f"{self.combat_id_prefix}_{self._combat_seq:04d}"

        matchup_dict: dict[str, Any] = {
            "schema_version": 1,
            "name": f"{combat_id}_game{game_id:04d}_{stage_round}",
            "description": f"Visual Player-View opening snapshot captured at {stage_round} (Seat 0 vs Seat {opp_seat}).",
            "patch": self.data.patch,
            "seed": int(seed),
            "stage": int(stage),
            "sim_config_overrides": None,
            "blue": {
                "player_name": "Seat0 (Blue)",
                "augments": blue_augments,
                "units": blue_placements,
            },
            "red": {
                "player_name": f"Seat{opp_seat if opp_seat is not None else 'X'} (Red)",
                "augments": red_augments,
                "units": red_placements,
            },
        }

        # Track per-unit first casts & construct Track B `ReplayRecording` frames/events
        first_cast_sec_by_uid: dict[int, float] = {}
        prev_mana_by_uid: dict[int, float] = {}
        prev_alive_set: set[int] = set(range(len(canonical_meta)))
        replay_frames: list[dict[str, Any]] = []
        replay_events: list[dict[str, Any]] = []

        for fr_idx, cfr in enumerate(clean_frames):
            t_sec = round(float(cfr.time_sec), 4)
            tick = int(round(t_sec * 30.0))
            overtime_stacks = int(max(0.0, t_sec - 30.0)) + 1 if t_sec >= 30.0 else 0

            alive_by_cid: dict[int, BoardUnitView] = {}
            for u in cfr.units:
                if not u.alive:
                    continue
                cid_idx = visual_to_canonical.get(u.unit_id)
                if cid_idx is None:
                    continue
                alive_by_cid[cid_idx] = u

                # Primary first-cast detection: visual casting halo (`CASTING_HALO_RGB`)
                # Fallback: sharp mana bar reset from >=0.75 to <=0.12
                prev_m = prev_mana_by_uid.get(cid_idx, 0.0)
                if cid_idx not in first_cast_sec_by_uid:
                    if u.casting or (prev_m >= 0.75 and u.mana_ratio <= 0.12 and fr_idx > 0):
                        first_cast_sec_by_uid[cid_idx] = t_sec
                        replay_events.append(
                            {
                                "tick": tick,
                                "time_sec": t_sec,
                                "depth": 0,
                                "kind": "SpellCast",
                                "source": cid_idx,
                                "target": None,
                                "amount": canonical_meta[cid_idx]["max_mana"],
                            }
                        )
                prev_mana_by_uid[cid_idx] = u.mana_ratio

            # Detect visual deaths for Track B event log
            cur_alive_set = set(alive_by_cid.keys())
            for dead_cid in sorted(prev_alive_set - cur_alive_set):
                replay_events.append(
                    {
                        "tick": tick,
                        "time_sec": t_sec,
                        "depth": 0,
                        "kind": "DamageKill",
                        "source": None,
                        "target": dead_cid,
                        "amount": 0.0,
                    }
                )
            prev_alive_set = cur_alive_set

            # Build Track B `ReplayUnitFrame` entries for all units
            unit_frames: list[dict[str, Any]] = []
            for m in canonical_meta:
                cid_idx = m["unit_id"]
                u = alive_by_cid.get(cid_idx)
                base_hp = float(m["_base_hp"])
                max_mana = float(m["max_mana"])
                if u is not None:
                    tile = max(0, min(55, u.tile_id))
                    px, py = _tile_center_xy(u.row, u.col)
                    hp_val = round(u.hp_ratio * base_hp, 1)
                    mana_val = round(u.mana_ratio * max_mana, 1)
                    unit_frames.append(
                        {
                            "id": cid_idx,
                            "alive": True,
                            "pending_death": False,
                            "reserved_tile": tile,
                            "hitbox_tile": tile,
                            "pos_x": px,
                            "pos_y": py,
                            "hp": hp_val,
                            "max_hp": base_hp,
                            "shield_total": 0.0,
                            "shields": [],
                            "mana": mana_val,
                            "max_mana": max_mana,
                            "banked_mana": 0.0,
                            "mana_lock_timer": 0.0,
                            "cc_timer": 0.0,
                            "untargetable": "Targetable",
                            "target": None,
                            "aa_phase": "Idle",
                            "casting": bool(u.casting),
                            "burning": False,
                            "grievous_wounds": False,
                            "stats": {
                                "ad": 60.0,
                                "ap": 100.0,
                                "armor": 40.0,
                                "mr": 40.0,
                                "as": 0.75,
                                "crit_rate": 0.25,
                                "crit_mult": 1.4,
                                "dmg_amp": 0.0,
                                "omnivamp": 0.0,
                                "heal_shield_power": 0.0,
                            },
                            "damage_dealt": 0.0,
                            "damage_taken": 0.0,
                            "healing_done": 0.0,
                            "shielding_done": 0.0,
                            "kills": 0,
                        }
                    )
                else:
                    unit_frames.append(
                        {
                            "id": cid_idx,
                            "alive": False,
                            "pending_death": False,
                            "reserved_tile": 0,
                            "hitbox_tile": 0,
                            "pos_x": 0.0,
                            "pos_y": 0.0,
                            "hp": 0.0,
                            "max_hp": base_hp,
                            "shield_total": 0.0,
                            "shields": [],
                            "mana": 0.0,
                            "max_mana": max_mana,
                            "banked_mana": 0.0,
                            "mana_lock_timer": 0.0,
                            "cc_timer": 0.0,
                            "untargetable": "Targetable",
                            "target": None,
                            "aa_phase": "Idle",
                            "casting": False,
                            "burning": False,
                            "grievous_wounds": False,
                            "stats": {
                                "ad": 0.0,
                                "ap": 100.0,
                                "armor": 0.0,
                                "mr": 0.0,
                                "as": 0.0,
                                "crit_rate": 0.25,
                                "crit_mult": 1.4,
                                "dmg_amp": 0.0,
                                "omnivamp": 0.0,
                                "heal_shield_power": 0.0,
                            },
                            "damage_dealt": 0.0,
                            "damage_taken": 0.0,
                            "healing_done": 0.0,
                            "shielding_done": 0.0,
                            "kills": 0,
                        }
                    )

            replay_frames.append(
                {
                    "tick": tick,
                    "time_sec": t_sec,
                    "overtime_stacks": overtime_stacks,
                    "units": unit_frames,
                    "projectiles": [],
                    "zones": [],
                }
            )

        # Final frame summary
        last_fr = clean_frames[-1]
        blue_surv = sum(
            1
            for u in last_fr.units
            if u.alive and not u.is_summon and (u.team == "Blue")
        )
        red_surv = sum(
            1
            for u in last_fr.units
            if u.alive and not u.is_summon and (u.team == "Red")
        )
        winner: WinnerName
        if last_fr.winner in ("Blue", "Red", "Draw"):
            winner = last_fr.winner  # type: ignore[assignment]
        elif blue_surv > red_surv:
            winner = "Blue"
        elif red_surv > blue_surv:
            winner = "Red"
        else:
            winner = "Draw"

        duration_sec = round(float(last_fr.time_sec), 4)
        if last_fr.blue_remaining_hp is not None:
            blue_rem_hp = round(float(last_fr.blue_remaining_hp), 2)
        else:
            blue_rem_hp = round(
                sum(
                    u.hp_ratio * canonical_meta[visual_to_canonical[u.unit_id]]["_base_hp"]
                    for u in last_fr.units
                    if u.alive and u.team == "Blue" and u.unit_id in visual_to_canonical
                ),
                2,
            )
        if last_fr.red_remaining_hp is not None:
            red_rem_hp = round(float(last_fr.red_remaining_hp), 2)
        else:
            red_rem_hp = round(
                sum(
                    u.hp_ratio * canonical_meta[visual_to_canonical[u.unit_id]]["_base_hp"]
                    for u in last_fr.units
                    if u.alive and u.team == "Red" and u.unit_id in visual_to_canonical
                ),
                2,
            )

        unit_first_casts = [
            {
                "unit_id": m["unit_id"],
                "team": m["team"],
                "champion_id": m["champion_id"],
                "first_cast_sec": first_cast_sec_by_uid[m["unit_id"]],
            }
            for m in canonical_meta
            if m["unit_id"] in first_cast_sec_by_uid
        ]

        # Strip private `_base_hp` from ReplayUnitMeta before emitting Track B JSON
        public_units_meta = [
            {k: v for k, v in m.items() if not k.startswith("_")}
            for m in canonical_meta
        ]

        visual_replay_track_b: dict[str, Any] = {
            "schema_version": 1,
            "track_label": f"Live GUI Visual Track B ({stage_round}, {combat_id})",
            "patch": self.data.patch,
            "seed": int(seed),
            "stage": int(stage),
            "dt": round(1.0 / 30.0, 6),
            "board": {"rows": 8, "cols": 7},
            "units_meta": public_units_meta,
            "frames": replay_frames,
            "events": replay_events,
            "outcome": {
                "winner": winner,
                "duration_sec": duration_sec,
                "surviving_non_summon_count": [blue_surv, red_surv],
                "outcome_hash": f"visual-track-b-{combat_id}",
            },
        }

        record: dict[str, Any] = {
            "combat_id": combat_id,
            "game_id": int(game_id),
            "stage_round": stage_round,
            "stage": int(stage),
            "seed": int(seed),
            "matchup": matchup_dict,
            "observed": {
                "winner": winner,
                "duration_sec": duration_sec,
                "surviving_non_summon_count": [blue_surv, red_surv],
                "blue_remaining_hp": blue_rem_hp,
                "red_remaining_hp": red_rem_hp,
                "unit_first_casts": unit_first_casts,
            },
            "visual_replay_track_b": visual_replay_track_b,
        }

        # Write individual combat truth JSON (compact C encoder for fast 50-game soak)
        out_path = self.combat_dir / f"{combat_id}.json"
        out_path.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
        self.written_paths.append(out_path)

        # Keep lightweight corpus entry (include Track B on first 3 combats so corpus stays nimble)
        corpus_entry = dict(record)
        if self._combat_seq > 3:
            corpus_entry["visual_replay_track_b"] = None
            corpus_entry["visual_replay_track_b_path"] = str(out_path)
        self.records_summary.append(corpus_entry)

        # Remember a rich Stage 4+ combat for dedicated dual-track web-replay export!
        n_units = len(blue_placements) + len(red_placements)
        if stage >= 4 and len(unit_first_casts) >= 4:
            if self.best_stage4_sample is None or n_units > (
                len(self.best_stage4_sample["matchup"]["blue"]["units"])
                + len(self.best_stage4_sample["matchup"]["red"]["units"])
            ):
                self.best_stage4_sample = record
        elif self.best_stage4_sample is None and len(unit_first_casts) >= 1:
            self.best_stage4_sample = record

        return record

    def write_corpus(self) -> Path:
        """Write aggregated `combat_truth_corpus.json` and sample Track B replay JSON."""
        corpus_path = self.out_dir / "combat_truth_corpus.json"
        payload = {
            "schema_version": 1,
            "patch": self.data.patch,
            "total_combats": len(self.records_summary),
            "combats": self.records_summary,
        }
        corpus_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

        if self.best_stage4_sample is not None:
            sample_dir = self.out_dir / "dual_track_sample"
            sample_dir.mkdir(parents=True, exist_ok=True)
            (sample_dir / "track_b_visual.json").write_text(
                json.dumps(self.best_stage4_sample["visual_replay_track_b"], separators=(",", ":")),
                encoding="utf-8",
            )
            (sample_dir / "sample_matchup.json").write_text(
                json.dumps(self.best_stage4_sample["matchup"], indent=2),
                encoding="utf-8",
            )

        return corpus_path
